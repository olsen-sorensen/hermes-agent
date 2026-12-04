"""Inbound SimpleX files: the daemon is told to /freceive only for senders the gateway authorizes.

Drives the real adapter with the real GatewayRunner authorization callback wired as startup wires it;
only the daemon WebSocket write is stubbed.
"""
import asyncio
import copy

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig

OWNER, STRANGER = 4, 9


def _chat_item(contact_id, *, file_id, file_name, msg_type="file", text="hi"):
    return {
        "chatInfo": {"type": "direct", "contact": {"contactId": contact_id, "localDisplayName": "someone"}},
        "chatItem": {
            "chatDir": {"type": "directRcv"},
            "meta": {"itemTs": "2026-01-01T00:00:00Z"},
            "content": {"type": "rcvMsgContent", "msgContent": {"type": msg_type, "text": text}},
            "file": {"fileId": file_id, "fileName": file_name},
        },
    }


@pytest.fixture
def simplex(tmp_path, monkeypatch):
    from gateway.pairing import PairingStore
    from gateway.run import GatewayRunner
    from plugins.platforms.simplex.adapter import SimplexAdapter

    for key in ("GATEWAY_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS", "SIMPLEX_ALLOW_ALL_USERS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SIMPLEX_ALLOWED_USERS", str(OWNER))
    monkeypatch.setattr("gateway.pairing.PAIRING_DIR", tmp_path / "pairing")

    platform = Platform("simplex")
    adapter = SimplexAdapter(PlatformConfig(enabled=True, extra={"ws_url": "ws://127.0.0.1:1"}))
    sent, events = [], []

    async def send(command):
        sent.append(command)
    adapter._send_fire_and_forget = send

    async def capture(event):
        events.append(event)
    adapter.handle_message = capture
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={platform: adapter.config})
    runner.adapters = {platform: adapter}
    runner.pairing_store = PairingStore()
    adapter.set_authorization_check(runner._make_adapter_auth_check(platform))
    return adapter, sent, events


@pytest.mark.asyncio
async def test_xftp_file_is_received_only_for_authorized_senders(simplex):
    adapter, sent, _events = simplex

    for contact_id, file_id in ((STRANGER, 11), (OWNER, 12)):
        await adapter._handle_event({"resp": {
            "type": "rcvFileDescrReady", "rcvFileTransfer": {"fileId": file_id},
            "chatItem": _chat_item(contact_id, file_id=file_id, file_name="doc.pdf")}})

    assert sent == ["/freceive 12"]


@pytest.mark.asyncio
async def test_voice_note_is_received_only_for_authorized_senders(simplex):
    adapter, sent, events = simplex

    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [
        _chat_item(STRANGER, file_id=21, file_name="note.m4a", msg_type="voice", text="")]}})
    assert sent == []
    assert [e.source.user_id for e in events] == [str(STRANGER)]  # still dispatched so the runner can deny/pair
    assert events[0].media_urls == []

    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [
        _chat_item(OWNER, file_id=22, file_name="note.m4a", msg_type="voice", text="")]}})
    assert sent == ["/freceive 22"]
    assert 22 in adapter._pending_file_transfers


def _group_item(group_id, member_id, *, file_id):
    item = _chat_item(0, file_id=file_id, file_name="doc.pdf")
    item["chatInfo"] = {"type": "group", "groupInfo": {"groupId": group_id}}
    item["chatItem"]["chatDir"] = {"type": "groupRcv", "groupMember": {"memberId": member_id}}
    return item


async def _descr_ready(adapter, chat_item, file_id):
    await adapter._handle_event({"resp": {
        "type": "rcvFileDescrReady", "rcvFileTransfer": {"fileId": file_id}, "chatItem": chat_item}})


@pytest.mark.asyncio
async def test_group_file_is_received_only_from_authorized_members_of_allowed_groups(simplex):
    adapter, sent, _events = simplex
    adapter.group_allow_from = {"7"}

    await _descr_ready(adapter, _group_item(7, str(STRANGER), file_id=31), 31)
    await _descr_ready(adapter, _group_item(8, str(OWNER), file_id=32), 32)  # group not allowed
    await _descr_ready(adapter, _group_item(7, str(OWNER), file_id=33), 33)

    assert sent == ["/freceive 33"]


@pytest.mark.asyncio
async def test_unknown_chat_or_unwired_check_receives_nothing(simplex):
    adapter, sent, _events = simplex
    unknown = _chat_item(OWNER, file_id=41, file_name="doc.pdf")
    unknown["chatInfo"]["type"] = "local"
    await _descr_ready(adapter, unknown, 41)

    adapter.set_authorization_check(None)
    await _descr_ready(adapter, _chat_item(OWNER, file_id=42, file_name="doc.pdf"), 42)

    assert sent == []


def _image_item(contact_id, *, file_id, file_name="photo.jpg", text=""):
    """A photo whose chat item arrives before its XFTP download finishes: no fileSource yet."""
    item = _chat_item(contact_id, file_id=file_id, file_name=file_name, msg_type="image", text=text)
    return item


@pytest.mark.asyncio
async def test_image_without_its_download_is_deferred_instead_of_dropped(simplex):
    adapter, sent, events = simplex

    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [
        _image_item(OWNER, file_id=51)]}})

    assert sent == ["/freceive 51"]          # the gateway fetches the file itself
    assert events == []                       # nothing reaches the agent without the attachment
    assert 51 in adapter._pending_file_transfers


@pytest.mark.asyncio
async def test_deferred_image_is_delivered_once_the_transfer_completes(simplex, tmp_path):
    adapter, _sent, events = simplex
    item = _image_item(OWNER, file_id=61, text="was ist das?")
    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [item]}})

    photo = tmp_path / "photo.jpg"
    photo.write_bytes(b"\xff\xd8\xff\xd9")
    done = copy.deepcopy(item)
    done["chatItem"]["file"]["fileSource"] = {"filePath": str(photo)}
    await adapter._handle_event({"resp": {
        "type": "rcvFileComplete", "rcvFileTransfer": {"fileId": 61}, "chatItem": done}})

    assert len(events) == 1
    assert events[0].text == "was ist das?"
    assert events[0].media_urls == [str(photo)]
    assert events[0].media_types == ["image/jpg"]
    assert events[0].message_type.value == "photo"
    assert 61 not in adapter._pending_file_transfers
    assert 61 not in adapter._pending_file_timeouts


@pytest.mark.asyncio
async def test_path_pointing_at_a_file_still_downloading_is_not_delivered(simplex, tmp_path):
    """rcvInvitation fills fileSource.filePath before the bytes land (issue #55180, 2026-11-17):
    an existing path is not a delivered file, so the item must stay deferred."""
    adapter, sent, events = simplex
    target = tmp_path / "incoming.jpg"
    target.write_bytes(b"")  # parked at 0 bytes while the download runs
    item = _image_item(OWNER, file_id=57)
    item["chatItem"]["file"]["fileSource"] = {"filePath": str(target)}

    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [item]}})

    assert sent == ["/freceive 57"]
    assert events == []
    assert 57 in adapter._pending_file_transfers


@pytest.mark.asyncio
async def test_completion_path_is_read_from_rcv_file_transfer_too(simplex, tmp_path):
    """Some daemon versions report the path on the transfer and leave the chat item's file block bare."""
    adapter, _sent, events = simplex
    item = _image_item(OWNER, file_id=71)
    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [item]}})

    png = tmp_path / "x.png"
    png.write_bytes(b"\x89PNG\r\n")
    await adapter._handle_event({"resp": {
        "type": "rcvFileComplete", "rcvFileTransfer": {"fileId": 71, "fileSource": {"filePath": str(png)}}}})

    assert [e.media_urls for e in events] == [[str(png)]]


@pytest.mark.asyncio
async def test_completion_that_overtakes_the_chat_item_still_delivers(simplex, tmp_path):
    """Downloads start on rcvFileDescrReady, so a small file can complete before its chat item
    arrives; that completion carries the whole item and must deliver it."""
    adapter, _sent, events = simplex
    photo = tmp_path / "early.jpg"
    photo.write_bytes(b"\xff\xd8\xff\xd9")
    item = _image_item(OWNER, file_id=63, text="früh da")
    item["chatItem"]["file"]["fileSource"] = {"filePath": str(photo)}

    await adapter._handle_event({"resp": {"type": "rcvFileComplete",
                                          "rcvFileTransfer": {"fileId": 63}, "chatItem": item}})

    assert [e.media_urls for e in events] == [[str(photo)]]
    assert events[0].text == "früh da"

    # the now-late chat item must not deliver the same file a second time
    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [
        _image_item(OWNER, file_id=63, text="früh da")]}})
    assert len(events) == 1
    assert adapter._pending_file_transfers == {}


@pytest.mark.asyncio
async def test_transfer_that_never_completes_still_delivers_the_text(simplex):
    adapter, _sent, events = simplex
    adapter._file_wait_seconds = 0.05
    adapter._enqueue_text_event = lambda event: events.append(event)

    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [
        _image_item(OWNER, file_id=81, text="nur text")]}})
    assert events == []
    await asyncio.sleep(0.25)

    assert [e.text for e in events] == ["nur text"]
    assert events[0].media_urls == []
    assert 81 not in adapter._pending_file_transfers


@pytest.mark.asyncio
async def test_unauthorized_file_is_neither_requested_nor_deferred(simplex):
    adapter, sent, events = simplex

    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [
        _image_item(STRANGER, file_id=91)]}})

    assert sent == []
    assert adapter._pending_file_transfers == {}
    assert [e.media_urls for e in events] == [[]]  # text still dispatched so the runner can deny/pair

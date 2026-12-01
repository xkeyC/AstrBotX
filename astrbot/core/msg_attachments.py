"""Attachments of earlier chat messages, by id.

Group history (with the messages it quotes) and the persisted group history
show an image, voice, video or file as a placeholder. On a platform that can
fetch a message again by its id (NapCatQQ, through OneBot ``get_msg``), the
placeholder carries an attachment id ``<message id>:<n>``, ``n`` counting the
message's media parts (image, voice, video, file) from 0 in order.
``get_msg_attachment`` takes that id, fetches the message again (fresh download
links) and saves the attachment into the chat's workspace.

NapCat's message id is a hash of the QQ message and its chat, the same after a
restart, but NapCat resolves it from an in-memory table (the last 5000
messages, emptied on restart). A message it no longer knows is found by paging
back through the chat's history, which puts the ids it reads back in the table.
"""

from __future__ import annotations

import os
import re
import shutil
import ssl
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiohttp
import certifi

from astrbot import logger
from astrbot.core.message.components import File, Image, Record, Video
from astrbot.core.platform.message_type import MessageType

# Platform types whose placeholders carry attachment ids.
SUPPORTED_PLATFORMS = frozenset({"aiocqhttp"})
MEDIA_COMPONENTS = (Image, Record, Video, File)
# OneBot segment type -> attachment kind; the order of these segments in a
# message is the order of AstrBot's media components (the adapter keeps it).
_RAW_MEDIA_KINDS = {
    "image": "image",
    "record": "voice",
    "video": "video",
    "file": "file",
}
# Workspace folder an attachment is saved to when no file name is given.
ATTACHMENT_DIR = "attachments"
MAX_DOWNLOAD_BYTES = 200 * 1024 * 1024
_DOWNLOAD_TIMEOUT_S = 300
# Paging back through a chat's history for a message NapCat no longer knows:
# as far back as the persisted group history keeps (700 messages by default).
_SCAN_PAGE_SIZE = 100
_SCAN_MAX_PAGES = 10
_ID_RE = re.compile(r"^\s*(-?\d+):(\d+)\s*$")
_UNSAFE_NAME_CHARS = re.compile(r"[\x00-\x1f/\\:*?\"<>|]+")


class AttachmentError(Exception):
    """An attachment that cannot be fetched; the message is for the model."""


@dataclass
class FetchedAttachment:
    kind: str
    name: str
    path: str
    size: int


def platform_type(event: Any, context: Any = None) -> str:
    """The platform type a chat runs on, also for a scheduled or wake-up event
    (whose own platform name is ``cron``)."""
    name = str(event.get_platform_name() or "")
    if name != "cron":
        return name
    context = context or getattr(event, "context_obj", None)
    get_inst = getattr(context, "get_platform_inst", None)
    if not callable(get_inst):
        return ""
    try:
        platform = get_inst(event.get_platform_id())
        return str(platform.meta().name) if platform is not None else ""
    except Exception:  # noqa: BLE001 - a platform gone meanwhile
        return ""


def supports_ids(event: Any, context: Any = None) -> bool:
    """Whether attachments in this chat get ids get_msg_attachment can fetch."""
    try:
        return platform_type(event, context) in SUPPORTED_PLATFORMS
    except Exception:  # noqa: BLE001 - a bare or test event
        return False


def tool_available(event: Any, context: Any, runtime: str | None = None) -> bool:
    """Whether get_msg_attachment is offered: a group chat (where placeholders
    carry ids) on a supported platform, with the sandbox to save into (without
    it the model could not open a download, and the host would keep them)."""
    try:
        if event.get_message_type() != MessageType.GROUP_MESSAGE:
            return False
        if not supports_ids(event, context):
            return False
        if runtime is None:
            config = context.get_config(umo=event.unified_msg_origin) or {}
            runtime = (config.get("provider_settings") or {}).get(
                "computer_use_runtime"
            )
        return runtime == "sandbox"
    except Exception:  # noqa: BLE001 - a bare or test event
        return False


def make_id(message_id: Any, index: int) -> str | None:
    message_id = str(message_id or "").strip()
    if not message_id or not re.fullmatch(r"-?\d+", message_id):
        return None
    return f"{message_id}:{index}"


def parse_id(att_id: str) -> tuple[int, int]:
    match = _ID_RE.match(str(att_id or ""))
    if not match:
        raise AttachmentError(
            f"invalid attachment id {att_id!r}: expected '<message id>:<n>' "
            "as shown in the placeholder, e.g. '123456:0'."
        )
    return int(match.group(1)), int(match.group(2))


def media_ids(message_id: Any, chain: list) -> dict[int, str]:
    """Attachment ids of a message's media components, keyed by ``id(comp)``."""
    ids: dict[int, str] = {}
    index = 0
    for comp in chain or []:
        if isinstance(comp, MEDIA_COMPONENTS):
            att_id = make_id(message_id, index)
            if att_id:
                ids[id(comp)] = att_id
            index += 1
    return ids


def label(comp: Any, att_id: str | None, detail: str = "") -> str:
    """Placeholder of a media component: ``[Image id=123:0]``, ``[File: a.pdf]``."""
    if isinstance(comp, Image):
        head = "Image"
    elif isinstance(comp, Record):
        head = "Voice"
    elif isinstance(comp, Video):
        head = "Video"
    elif isinstance(comp, File):
        name = os.path.basename(str(getattr(comp, "name", "") or ""))
        head = f"File: {name}" if name else "File"
    else:
        head = comp.__class__.__name__
    text = f"[{head}"
    if att_id:
        text += f" id={att_id}"
    if detail:
        text += f": {detail}"
    return text + "]"


def chat_scope(event: Any) -> tuple[str, str]:
    """Which chat the event belongs to: ("group", group id) or ("private", user id)."""
    message_obj = getattr(event, "message_obj", None)
    session = getattr(event, "session", None)
    session_id = str(getattr(session, "session_id", "") or "")
    if event.get_message_type() == MessageType.GROUP_MESSAGE:
        group_id = str(getattr(message_obj, "group_id", "") or "")
        if not group_id:
            # A scheduled event has only its session: the group id, or
            # "<user>_<group>" with per-user group sessions.
            group_id = session_id.rsplit("_", 1)[-1]
        return "group", group_id
    user_id = str(event.get_sender_id() or "")
    if getattr(event, "get_platform_name", lambda: "")() == "cron" or not user_id:
        user_id = session_id
    return "private", user_id


def _call_action(event: Any):
    bot = getattr(event, "bot", None)
    api = getattr(bot, "api", None)
    call = getattr(api, "call_action", None) or getattr(bot, "call_action", None)
    if not callable(call):
        raise AttachmentError("this chat's platform client is not available.")
    # Routed to the bot account of this chat when several share the adapter,
    # as the adapter's own calls are. A scheduled event has no account id.
    self_id = ""
    if str(event.get_platform_name() or "") != "cron":
        self_id = str(event.get_self_id() or "")
    if not self_id.isdigit():
        return call

    async def routed(action: str, **params):
        return await call(action, self_id=int(self_id), **params)

    return routed


def _unwrap(ret: Any) -> dict:
    if isinstance(ret, dict) and isinstance(ret.get("data"), dict):
        return ret["data"]
    return ret if isinstance(ret, dict) else {}


def _safe_name(name: str, fallback: str) -> str:
    name = _UNSAFE_NAME_CHARS.sub("_", os.path.basename(str(name or ""))).strip(" .")
    if not name:
        name = fallback
    if len(name) > 120:
        stem, ext = os.path.splitext(name)
        name = stem[: 120 - len(ext[:16])] + ext[:16]
    return name


async def _download(url: str, path: str) -> int:
    """Streams a URL to a file, refusing more than MAX_DOWNLOAD_BYTES."""
    ssl_context = ssl.create_default_context(cafile=certifi.where())
    timeout = aiohttp.ClientTimeout(total=_DOWNLOAD_TIMEOUT_S)
    size = 0
    async with aiohttp.ClientSession(
        trust_env=True,
        timeout=timeout,
        connector=aiohttp.TCPConnector(ssl=ssl_context),
    ) as session:
        async with session.get(url) as resp:
            if resp.status >= 400:
                raise AttachmentError(f"download failed: HTTP {resp.status}.")
            if (resp.content_length or 0) > MAX_DOWNLOAD_BYTES:
                raise AttachmentError(_too_large(resp.content_length or 0))
            with open(path, "wb") as f:
                async for chunk in resp.content.iter_chunked(256 * 1024):
                    size += len(chunk)
                    if size > MAX_DOWNLOAD_BYTES:
                        raise AttachmentError(_too_large(size))
                    f.write(chunk)
    return size


def _too_large(size: int) -> str:
    return (
        f"the attachment is larger than {MAX_DOWNLOAD_BYTES // (1024 * 1024)} MB "
        f"({size // (1024 * 1024)} MB or more); not downloaded."
    )


def _write_base64(data: str, path: str) -> int:
    import base64

    raw = base64.b64decode(data.split(",", 1)[-1] if data.startswith("data:") else data)
    if len(raw) > MAX_DOWNLOAD_BYTES:
        raise AttachmentError(_too_large(len(raw)))
    with open(path, "wb") as f:
        f.write(raw)
    return len(raw)


async def _save_ref(ret: dict, path: str) -> int | None:
    """Saves what a NapCat file action returned: inline data or an http URL."""
    data = ret.get("base64")
    if isinstance(data, str) and data:
        return _write_base64(data, path)
    url = ret.get("url")
    if isinstance(url, str) and url.startswith(("http://", "https://")):
        return await _download(url, path)
    return None


async def fetch_napcat(
    event: Any, message_id: int, index: int, temp_dir: str
) -> FetchedAttachment:
    """Fetches an attachment of a message of this chat through NapCat."""
    call = _call_action(event)
    scope, chat_id = chat_scope(event)
    if not chat_id:
        raise AttachmentError("this chat could not be identified.")
    msg: dict = {}
    error: Exception | None = None
    try:
        msg = _unwrap(await call("get_msg", message_id=message_id))
    except Exception as e:  # noqa: BLE001 - ActionFailed and transport errors
        error = e
    if not msg:
        # Unknown to NapCat since a restart, or pushed out of its table.
        try:
            if await _scan_history(call, scope, chat_id, message_id):
                # Known to NapCat again: now with its download links.
                msg = _unwrap(await call("get_msg", message_id=message_id))
        except Exception as e:  # noqa: BLE001 - ActionFailed and transport errors
            error = error or e
    if not msg:
        detail = f": {error}" if error else ""
        raise AttachmentError(
            f"message {message_id} could not be fetched (recalled, too old or "
            f"not from this chat){detail}"
        )

    # Only messages of the chat the model is talking in.
    if not _in_chat(msg, scope, chat_id):
        raise AttachmentError(f"message {message_id} is not from this chat.")

    segments = msg.get("message")
    if not isinstance(segments, list):
        raise AttachmentError("the platform returned the message in an unknown form.")
    media = [
        seg
        for seg in segments
        if isinstance(seg, dict) and seg.get("type") in _RAW_MEDIA_KINDS
    ]
    if index >= len(media):
        raise AttachmentError(
            f"message {message_id} has {len(media)} attachment(s); no index {index}."
        )
    seg = media[index]
    kind = _RAW_MEDIA_KINDS[seg["type"]]
    data = seg.get("data") if isinstance(seg.get("data"), dict) else {}
    file_ref = str(data.get("file") or "")
    tmp = os.path.join(temp_dir, f"att_{uuid.uuid4().hex}")
    size: int | None = None
    name = ""
    done = False
    try:
        if kind == "image":
            name = _safe_name(file_ref, f"image_{message_id}_{index}.jpg")
            url = str(data.get("url") or "")
            if url.startswith(("http://", "https://")):
                size = await _download(url, tmp)
            elif file_ref:
                size = await _save_ref(
                    _unwrap(await call("get_image", file=file_ref)), tmp
                )
        elif kind == "voice":
            # QQ voice is SILK; NapCat converts it and returns the audio inline.
            name = f"voice_{message_id}_{index}.mp3"
            if file_ref:
                size = await _save_ref(
                    _unwrap(await call("get_record", file=file_ref, out_format="mp3")),
                    tmp,
                )
        elif kind == "video":
            name = f"video_{message_id}_{index}.mp4"
            url = str(data.get("url") or "")
            if url.startswith(("http://", "https://")):
                size = await _download(url, tmp)
            elif file_ref:
                size = await _save_ref(
                    _unwrap(await call("get_file", file=file_ref)), tmp
                )
        else:
            name = _safe_name(
                str(data.get("file_name") or data.get("name") or file_ref),
                f"file_{message_id}_{index}",
            )
            url = str(data.get("url") or "")
            if not url.startswith(("http://", "https://")):
                file_id = data.get("file_id")
                if not file_id:
                    raise AttachmentError("the file has no file id.")
                if scope == "group":
                    ret = await call(
                        "get_group_file_url", file_id=file_id, group_id=int(chat_id)
                    )
                else:
                    ret = await call("get_private_file_url", file_id=file_id)
                url = str(_unwrap(ret).get("url") or "")
            if url.startswith(("http://", "https://")):
                size = await _download(url, tmp)
        if size is None:
            raise AttachmentError(
                f"the {kind} has no download link (it may have expired on QQ)."
            )
        done = True
    except AttachmentError:
        raise
    except Exception as e:  # noqa: BLE001 - ActionFailed, network
        logger.warning("get_msg_attachment %s:%s failed: %s", message_id, index, e)
        raise AttachmentError(f"the {kind} could not be downloaded: {e}") from e
    finally:
        # Also when cancelled: no partial download is left behind.
        if not done:
            _remove(tmp)
    return FetchedAttachment(kind=kind, name=name, path=tmp, size=size)


def _in_chat(msg: dict, scope: str, chat_id: str) -> bool:
    if scope == "group":
        return str(msg.get("group_id") or "") == chat_id
    sender = msg.get("sender") if isinstance(msg.get("sender"), dict) else {}
    return msg.get("message_type") == "private" and chat_id in {
        str(msg.get("user_id") or ""),
        str(sender.get("user_id") or ""),
    }


async def _scan_history(call, scope: str, chat_id: str, message_id: int):
    """Pages back through this chat's history for a message by its id."""
    if scope == "group":
        action, params = "get_group_msg_history", {"group_id": chat_id}
    else:
        action, params = "get_friend_msg_history", {"user_id": chat_id}
    start: str | None = None
    for _ in range(_SCAN_MAX_PAGES):
        # Without download links: each would cost NapCat a request per
        # attachment. The message found is fetched again for its links.
        page = dict(params, count=_SCAN_PAGE_SIZE, disable_get_url=True)
        if start is not None:
            page["message_seq"] = start
        messages = [
            m
            for m in (_unwrap(await call(action, **page)).get("messages") or [])
            if isinstance(m, dict)
        ]
        for msg in messages:
            if str(msg.get("message_id")) == str(message_id):
                return msg
        if not messages:
            return None
        oldest = min(messages, key=lambda m: int(m.get("time") or 0))
        next_start = str(oldest.get("message_id") or "")
        if not next_start or next_start == start:
            return None
        start = next_start
    return None


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


async def fetch(event: Any, att_id: str, temp_dir: str, context: Any = None):
    """Fetches an attachment by id into ``temp_dir``."""
    message_id, index = parse_id(att_id)
    platform = platform_type(event, context)
    if platform == "aiocqhttp":
        try:
            os.makedirs(temp_dir, exist_ok=True)
        except OSError as e:
            raise AttachmentError(f"no room for the download: {e}") from e
        return await fetch_napcat(event, message_id, index, temp_dir)
    raise AttachmentError(
        f"attachments cannot be fetched on this platform ({platform or 'unknown'})."
    )


def workspace_target(filename: str | None, att_id: str, name: str) -> str:
    """Workspace-relative path to save an attachment at.

    Raises:
        AttachmentError: The requested name leaves the workspace.
    """
    if filename and str(filename).strip():
        rel = str(filename).strip().replace("\\", "/")
        if rel.startswith("/workspace/"):
            rel = rel[len("/workspace/") :]
        parts = [p for p in rel.split("/") if p not in ("", ".")]
        if rel.startswith("/") or not parts or ".." in parts:
            raise AttachmentError(
                "filename must be a path relative to your workspace, without '..'."
            )
        return "/".join(parts)
    message_id, index = parse_id(att_id)
    return f"{ATTACHMENT_DIR}/{message_id}_{index}_{name}"


def copy_into(src: str, root: Path, rel: str) -> Path:
    target = (root / rel).resolve(strict=False)
    if not target.is_relative_to(root.resolve(strict=False)):
        raise AttachmentError("filename leaves the workspace.")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, target)
    return target

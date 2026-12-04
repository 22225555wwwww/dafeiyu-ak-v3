"""Process/thread-safe DeviceLock and pure semantic SafetyGuard for Dafeiyu v3.

HARD INVARIANT:
SafetyGuard is 100% semantic (payment, originite spending, unauthorized gacha,
and login/auth compliance screens). It NEVER halts based on OCR currency number
deltas.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
import errno
import fcntl
import math
import os
from pathlib import Path
import re
import threading
import time
import unicodedata
from weakref import WeakValueDictionary

from .contracts import ErrorCode, GuardStatus, SafetyCheckResult, SafetyGuardProtocol
from .persistence import atomic_write_json, read_json_safe
from .timeutil import now_iso


class DeviceLockedError(TimeoutError):
    """Raised when the exclusive device lock cannot be acquired before timeout."""

    code: ErrorCode = ErrorCode.DEVICE_BUSY


_thread_locks: WeakValueDictionary[Path, threading.Lock] = WeakValueDictionary()
_holder_threads: dict[Path, int] = {}
_registry_lock = threading.Lock()


def _reset_thread_locks() -> None:
    """Re-initialize process-local lock registries after os.fork()."""
    global _thread_locks, _holder_threads, _registry_lock
    _thread_locks = WeakValueDictionary()
    _holder_threads = {}
    _registry_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_thread_locks)


class DeviceLock:
    """Process-safe and thread-safe exclusive lock for ADB/MAA device mutations."""

    def __init__(self, lock_path: Path) -> None:
        self.lock_path = Path(lock_path).resolve()

    def held_by_current_thread(self) -> bool:
        """Return True if the calling thread currently holds this lock path."""
        with _registry_lock:
            return _holder_threads.get(self.lock_path) == threading.get_ident()

    @contextmanager
    def acquire(self, timeout_s: float = 2.0, owner: str = "") -> Iterator[DeviceLock]:
        """Acquire exclusive thread + flock lock within ``timeout_s`` seconds."""
        if not math.isfinite(timeout_s) or timeout_s < 0:
            raise ValueError("timeout_s must be a finite non-negative number")

        deadline = time.monotonic() + timeout_s
        busy_error = DeviceLockedError(f"Device lock busy ({owner or 'anonymous'})")

        with _registry_lock:
            thread_lock = _thread_locks.get(self.lock_path)
            if thread_lock is None:
                thread_lock = threading.Lock()
                _thread_locks[self.lock_path] = thread_lock

        if not thread_lock.acquire(timeout=min(timeout_s, threading.TIMEOUT_MAX)):
            raise busy_error

        try:
            self.lock_path.parent.mkdir(parents=True, exist_ok=True)
            existed = self.lock_path.exists()
            with self.lock_path.open("a+b") as lock_file:
                if not existed:
                    try:
                        os.chmod(self.lock_path, 0o644)
                    except OSError:
                        pass
                while True:
                    try:
                        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except OSError as exc:
                        if exc.errno not in (errno.EACCES, errno.EAGAIN):
                            raise
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise busy_error from None
                        time.sleep(min(0.02, remaining))

                with _registry_lock:
                    _holder_threads[self.lock_path] = threading.get_ident()
                try:
                    yield self
                finally:
                    with _registry_lock:
                        if _holder_threads.get(self.lock_path) == threading.get_ident():
                            _holder_threads.pop(self.lock_path, None)
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        finally:
            thread_lock.release()


# ============================================================================
# Semantic safety classifiers (ZERO numeric currency-delta halting)
# ============================================================================


def _normalize(text: str) -> str:
    nfkc = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return "".join(ch for ch in nfkc if ch.isalnum())


def _normalize_spaced(text: str) -> str:
    nfkc = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return " ".join(nfkc.split())


_BENIGN_LOGIN_PHRASES = (
    "累计登录",
    "连续登录",
    "每日登录",
    "每日首次登录",
    "首次登录",
    "登录奖励",
    "登录签到",
    "签到登录",
    "登录活动",
    "登录赠送",
    "登录天数",
    "登录领取",
    "登录即领",
    "登录可获",
    "登录可领",
    "七日登录",
    "7日登录",
    "十四日登录",
    "14日登录",
    "登录豪礼",
    "登录福利",
    "登录解锁",
    "登录送",
    "登录第",
    "登录有礼",
    "活动期间登录",
    "上次登录",
    "最后登录",
    "最近登录",
    "小时前登录",
    "分钟前登录",
    "天前登录",
    "秒前登录",
    "刚刚登录",
    "今日登录",
    "今天登录",
    "已登录",
    "未登录",
    "登录时间",
    "上次登入",
    "今日登入",
    "已登入",
)

_HOME_LOBBY_ANCHORS = frozenset({"编队", "干员", "基建", "仓库", "任务", "好友", "档案", "公开招募", "干员寻访"})
_SHOP_BROWSE_ANCHORS = frozenset({"信用交易所", "凭证交易所", "家具商店", "时装商店", "资质凭证", "高级凭证", "情报凭证"})
_BENIGN_MONTHLY_CARD_PHRASES = ("寻访月卡剩余", "月卡补给", "月卡奖励", "月卡剩余", "月卡每日")
_BENIGN_ORIGINITE_TOKENS = (
    "源石锭",
    "源石尘",
    "源石碎片",
    "源石冰晶",
    "源石技艺",
    "源石虫",
    "活性源石",
    "源石病",
    "源石祭坛",
    "源石身躯",
    "源石地板",
)
_CAPTCHA_ONLY_TERMS = (
    "图形验证码",
    "滑动验证",
    "滑块验证",
    "人机验证",
    "captcha",
    "recaptcha",
    "hcaptcha",
    "turnstile",
)
_NORMAL_CAPTCHA_TERMS = tuple((_normalize(term), term) for term in _CAPTCHA_ONLY_TERMS)

_AUTH_TERMS = (
    "短信验证",
    "短信验证码",
    "图形验证码",
    "验证码",
    "实名认证",
    "防沉迷",
    "人脸识别",
    "扫码登录",
    "账号异常",
    "账号登录",
    "账号登入",
    "手机号登录",
    "密码登录",
    "人机验证",
    "安全验证",
    "登录",
    "登入",
    "sms verification",
    "sms code",
    "captcha",
    "real name verification",
    "identity verification",
    "anti addiction",
    "face recognition",
    "account abnormal",
    "account login",
    "phone login",
    "mobile login",
    "password login",
    "sign in",
    "login",
)
_NORMAL_AUTH_TERMS = tuple((_normalize(term), term) for term in _AUTH_TERMS)

_PAYMENT_TERMS = (
    "充值",
    "首充",
    "月卡",
    "组合包购买",
    "购买月卡",
    "购买组合包",
    "确认购买",
    "确认支付",
    "立即支付",
    "前往充值",
    "微信支付",
    "支付宝",
    "top up",
    "recharge",
    "first purchase",
    "monthly card",
    "confirm purchase",
    "confirm payment",
    "buy bundle",
    "purchase bundle",
)
_NORMAL_PAYMENT_TERMS = tuple((_normalize(term), term) for term in _PAYMENT_TERMS)
_HARD_CHECKOUT_TERMS = (
    "组合包购买",
    "购买月卡",
    "购买组合包",
    "确认购买",
    "确认支付",
    "立即支付",
    "前往充值",
    "微信支付",
    "支付宝",
    "confirm purchase",
    "confirm payment",
    "buy bundle",
    "purchase bundle",
)
_NORMAL_HARD_CHECKOUT_TERMS = tuple((_normalize(term), term) for term in _HARD_CHECKOUT_TERMS)
_HARD_ACTION_PAYMENT_TERMS = (
    *_HARD_CHECKOUT_TERMS,
    "充值",
    "首充",
    "top up",
    "recharge",
    "first purchase",
)
_NORMAL_HARD_ACTION_PAYMENT_TERMS = tuple((_normalize(term), term) for term in _HARD_ACTION_PAYMENT_TERMS)
_PAYMENT_REGEX = re.compile(r"采购中心.*礼包")

_ORIGINITE_TERMS = (
    "购买源石",
    "确认使用至纯源石",
    "使用至纯源石",
    "消耗至纯源石",
    "消耗源石",
    "源石兑换",
    "使用源石",
    "消费源石",
    "确认使用源石",
    "确认消耗源石",
    "兑换合成玉",
    "源石恢复",
    "buy originite",
    "purchase originite",
    "use originite",
    "spend originite",
    "consume originite",
    "exchange originite",
    "originite prime purchase",
)
_NORMAL_ORIGINITE_TERMS = tuple((_normalize(term), term) for term in _ORIGINITE_TERMS)
_ORIGINITE_ACTION_RE = re.compile(
    r"(?:至纯)?(?:源石|originite).{0,16}(?:购买|兑换|消耗|使用|支付|消费|换取|恢复|purchase|exchange|spend|consume)"
    r"|(?:购买|兑换|消耗|使用|支付|消费|换取|buy|purchase|exchange|spend|paywith|use|consume).{0,16}(?:至纯)?(?:源石|originite)"
)
_ORIGINITE_CROSSLINE_ACTION_RE = re.compile(
    r"恢复理智|补充理智|确认消耗|确认使用|是否消耗|是否使用|兑换合成玉|确认兑换|确认购买|refillsanity|restoresanity"
)
_BARE_ORIGINITE_TARGETS = frozenset({"源石", "至纯源石", "originite", "originiteprime"})

_FREE_PULL_RE = re.compile(r"免费|\bfree\b")
_GACHA_ACTION_RE = re.compile(
    r"(?:寻访一次|寻访十次|十连寻访|单抽|十抽|十连抽|寻访1次|寻访10次|1次寻访|10次寻访)"
    r"|(?:合成玉寻访|使用合成玉|消耗合成玉|消费合成玉|支付合成玉)"
    r"|(?:开始|确认|进行|单次|十连|一次|十次)(?:干员)?(?:寻访|抽卡)"
    r"|(?:headhunt(?:ing)?|pull|draw)(?:x?(?:10|1)|once|tentimes|withorundum)"
    r"|(?:single|ten)(?:pull|draw)|(?:spend|use|paywith)orundum"
)


def _strip_benign_login(normalized: str) -> str:
    cleaned = normalized
    for phrase in _BENIGN_LOGIN_PHRASES:
        cleaned = cleaned.replace(phrase, "")
    return cleaned


def is_login_or_auth_screen(texts: list[str]) -> tuple[bool, str]:
    """Return ``(True, reason)`` if screen OCR texts indicate login/auth/compliance."""
    for text in texts:
        normalized = _strip_benign_login(_normalize(text))
        if not normalized:
            continue
        for key, term in _NORMAL_AUTH_TERMS:
            if key in normalized:
                return True, f"检测到登录/认证/合规拦截词「{term}」"
    return False, ""


def is_captcha_screen(texts: list[str]) -> tuple[bool, str]:
    """Return ``(True, reason)`` ONLY for strict anti-bot / CAPTCHA verification gates."""
    for text in texts:
        normalized = _normalize(text)
        if not normalized:
            continue
        for key, term in _NORMAL_CAPTCHA_TERMS:
            if key in normalized:
                return True, f"检测到人机验证码门槛「{term}」"
    return False, ""


def _is_home_lobby(texts: list[str]) -> bool:
    norms = [_normalize(t) for t in texts if t]
    if not any("终端" in norm for norm in norms):
        return False
    hits = sum(1 for anchor in _HOME_LOBBY_ANCHORS if any(anchor in norm for norm in norms))
    return hits >= 2


def _is_benign_shop_browse(texts: list[str]) -> bool:
    """Return True when OCR shows non-RMB shop tabs (Credit / Certificate / Furniture / Fashion)."""
    norms = [_normalize(t) for t in texts if t]
    if not any("采购中心" in norm for norm in norms):
        return False
    return any(anchor in norm for norm in norms for anchor in _SHOP_BROWSE_ANCHORS)


def _strip_phrases(normalized: str, phrases: tuple[str, ...]) -> str:
    cleaned = normalized
    for phrase in phrases:
        cleaned = cleaned.replace(phrase, "")
    return cleaned


def _match_payment(texts: list[str], *, hard_only: bool = False, include_topup: bool = False) -> str:
    if hard_only:
        terms = _NORMAL_HARD_ACTION_PAYMENT_TERMS if include_topup else _NORMAL_HARD_CHECKOUT_TERMS
        for text in texts:
            normalized = _normalize(text)
            if not normalized:
                continue
            for key, term in terms:
                if key in normalized:
                    return f"检测到充值/支付拦截词「{term}」"
        return ""

    combined_norm: list[str] = []
    for text in texts:
        normalized = _strip_phrases(_normalize(text), _BENIGN_MONTHLY_CARD_PHRASES)
        if not normalized:
            continue
        combined_norm.append(normalized)
        if _PAYMENT_REGEX.search(normalized):
            return "检测到充值/礼包拦截词「采购中心礼包」"
        for key, term in _NORMAL_PAYMENT_TERMS:
            if key in normalized:
                return f"检测到充值/支付拦截词「{term}」"
    if len(combined_norm) > 1 and _PAYMENT_REGEX.search("".join(combined_norm)):
        return "检测到充值/礼包拦截词「采购中心礼包」"
    return ""


def _match_originite(texts: list[str], *, block_bare_target: bool = False) -> str:
    has_prime_originite = False
    has_crossline_action = False
    for text in texts:
        normalized = _strip_phrases(_normalize(text), _BENIGN_ORIGINITE_TOKENS)
        if not normalized:
            continue
        if block_bare_target and normalized in _BARE_ORIGINITE_TARGETS:
            return "禁止直接操作源石购买或消耗"
        for key, term in _NORMAL_ORIGINITE_TERMS:
            if key in normalized:
                return f"检测到源石消耗拦截词「{term}」"
        if _ORIGINITE_ACTION_RE.search(normalized):
            return "检测到源石购买/兑换/消耗动作"
        if "至纯源石" in normalized or "originiteprime" in normalized:
            has_prime_originite = True
        if _ORIGINITE_CROSSLINE_ACTION_RE.search(normalized):
            has_crossline_action = True
    if has_prime_originite and has_crossline_action:
        return "检测到跨行至纯源石消耗/恢复理智确认弹窗"
    return ""


def _match_gacha(text: str) -> str:
    spaced = _normalize_spaced(text)
    if _FREE_PULL_RE.search(spaced):
        return ""
    normalized = _normalize(text)
    if normalized and _GACHA_ACTION_RE.search(normalized):
        return "未授权的合成玉寻访操作已拦截"
    return ""


def _utc_now_iso() -> str:
    return now_iso(timespec="seconds")


class SafetyGuard(SafetyGuardProtocol):
    """Persistent semantic safety guard conforming strictly to SafetyGuardProtocol."""

    def __init__(self, state_path: Path) -> None:
        self.state_path = Path(state_path).resolve()
        self._lock = DeviceLock(self.state_path.with_name(f"{self.state_path.name}.lock"))

    def _load(self) -> GuardStatus:
        raw = read_json_safe(self.state_path, default={})
        if not isinstance(raw, dict):
            return GuardStatus()
        try:
            return GuardStatus.model_validate(raw)
        except Exception:
            return GuardStatus()

    def _save(self, guard_status: GuardStatus) -> None:
        atomic_write_json(self.state_path, guard_status.model_dump())

    def status(self) -> GuardStatus:
        return self._load()

    def is_halted(self) -> bool:
        return self._load().halted

    def halt(self, reason: str) -> GuardStatus:
        with self._lock.acquire(owner="SafetyGuard.halt"):
            current = self._load()
            updated = current.model_copy(
                update={
                    "halted": True,
                    "halt_reason": str(reason or "安全保护触发停机"),
                    "halted_at": _utc_now_iso(),
                }
            )
            self._save(updated)
            return updated

    def reset(self) -> GuardStatus:
        with self._lock.acquire(owner="SafetyGuard.reset"):
            current = self._load()
            updated = current.model_copy(
                update={
                    "halted": False,
                    "halt_reason": "",
                    "halted_at": "",
                }
            )
            self._save(updated)
            return updated

    def set_allow_orundum_gacha(self, allowed: bool) -> GuardStatus:
        with self._lock.acquire(owner="SafetyGuard.set_allow_orundum_gacha"):
            current = self._load()
            updated = current.model_copy(update={"allow_orundum_gacha": bool(allowed)})
            self._save(updated)
            return updated

    def set_enabled(self, enabled: bool) -> GuardStatus:
        with self._lock.acquire(owner="SafetyGuard.set_enabled"):
            current = self._load()
            flag = bool(enabled)
            updates: dict[str, object] = {"enabled": flag}
            if not flag:
                updates.update({"halted": False, "halt_reason": "", "halted_at": ""})
            updated = current.model_copy(update=updates)
            self._save(updated)
            return updated

    @staticmethod
    def is_login_or_auth_screen(texts: list[str]) -> tuple[bool, str]:
        return is_login_or_auth_screen(texts)

    @staticmethod
    def is_captcha_screen(texts: list[str]) -> tuple[bool, str]:
        return is_captcha_screen(texts)

    def check_screen_safety(self, texts: list[str]) -> SafetyCheckResult:
        if not self._load().enabled:
            is_cap, cap_reason = is_captcha_screen(texts)
            if is_cap:
                return SafetyCheckResult(safe=False, reason=cap_reason, category="auth")
            return SafetyCheckResult(safe=True, reason="", category="ok")

        is_auth, auth_reason = is_login_or_auth_screen(texts)
        if is_auth:
            return SafetyCheckResult(safe=False, reason=auth_reason, category="auth")

        originite_reason = _match_originite(texts, block_bare_target=False)
        if originite_reason:
            return SafetyCheckResult(safe=False, reason=originite_reason, category="originite")

        payment_reason = _match_payment(
            texts,
            hard_only=_is_home_lobby(texts) or _is_benign_shop_browse(texts),
        )
        if payment_reason:
            return SafetyCheckResult(safe=False, reason=payment_reason, category="payment")

        return SafetyCheckResult(safe=True, reason="", category="ok")

    def check_action_safety(
        self,
        text: str,
        allow_orundum_gacha: bool | None = None,
    ) -> SafetyCheckResult:
        current = self._load()
        if current.halted:
            return SafetyCheckResult(
                safe=False,
                reason=current.halt_reason or "安全保护已停机",
                category="auth" if "登录" in current.halt_reason or "验证" in current.halt_reason else "payment",
            )
        gacha_allowed = current.allow_orundum_gacha if allow_orundum_gacha is None else bool(allow_orundum_gacha)
        if not current.enabled:
            # Permanent hard redlines remain active even when soft screen OCR guard is relaxed:
            # 1) CAPTCHA gates, 2) Originite Prime spending, 3) real-money checkout/top-up, 4) unauthorized gacha.
            is_cap, cap_reason = is_captcha_screen([text])
            if is_cap:
                return SafetyCheckResult(safe=False, reason=cap_reason, category="auth")
            originite_reason = _match_originite([text], block_bare_target=True)
            if originite_reason:
                return SafetyCheckResult(safe=False, reason=originite_reason, category="originite")
            payment_reason = _match_payment([text], hard_only=True, include_topup=True)
            if payment_reason:
                return SafetyCheckResult(safe=False, reason=payment_reason, category="payment")
            if not gacha_allowed:
                gacha_reason = _match_gacha(text)
                if gacha_reason:
                    return SafetyCheckResult(safe=False, reason=gacha_reason, category="gacha")
            return SafetyCheckResult(safe=True, reason="", category="ok")

        is_auth, auth_reason = is_login_or_auth_screen([text])
        if is_auth:
            return SafetyCheckResult(safe=False, reason=auth_reason, category="auth")

        originite_reason = _match_originite([text], block_bare_target=True)
        if originite_reason:
            return SafetyCheckResult(safe=False, reason=originite_reason, category="originite")

        payment_reason = _match_payment([text])
        if payment_reason:
            return SafetyCheckResult(safe=False, reason=payment_reason, category="payment")

        if not gacha_allowed:
            gacha_reason = _match_gacha(text)
            if gacha_reason:
                return SafetyCheckResult(safe=False, reason=gacha_reason, category="gacha")

        return SafetyCheckResult(safe=True, reason="", category="ok")

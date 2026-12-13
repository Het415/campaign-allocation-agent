"""Multimodal creative inspection.

Two layers, both cached on disk so a rerun costs nothing:
  1. describe_media(): one vision call per asset. Images get a structured
     description (people, product details, background, verbatim text). Videos
     are sampled into timestamped frames and described as a timeline, so the
     planner can cite "00:03–00:04" style references.
  2. check_requirement(): at decision time, the planner asks whether a specific
     ad as delivered (the footage window that actually played, the still, the
     caption and CTA) satisfies a slot requirement from the ad-limit handoff.
     The vision model sees the actual frames for that window.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
import threading
from typing import Any

from .data import Dataset
from .llm import LLMClient, parse_json, text_of

_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


CHECK_PROMPT_VERSION = "v6"


def _lock_for(key: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(key, threading.Lock())


def _ffprobe_duration(path: str) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


def _frame(path: str, t: float, out: str, width: int) -> str:
    """Extract one frame at t seconds. A seek in the last few hundredths of a clip can land past the
    final decodable frame, so step back a little until ffmpeg writes a frame."""
    if os.path.exists(out):
        return out
    for back in (0.0, 0.1, 0.25, 0.5, 1.0):
        ts = max(t - back, 0.0)
        subprocess.run(
            ["ffmpeg", "-v", "quiet", "-y", "-ss", f"{ts:.3f}", "-i", path, "-frames:v", "1",
             "-vf", f"scale={width}:-2", "-q:v", "4", out],
            check=False,
        )
        if os.path.exists(out) and os.path.getsize(out) > 0:
            return out
        if ts == 0.0:
            break
    raise RuntimeError(f"could not extract a frame near t={t:.2f}s from {os.path.basename(path)}")


def _image(path: str, out: str, width: int) -> str:
    if not os.path.exists(out):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-vf", f"scale='min({width},iw)':-2", "-q:v", "3", out], check=True)
    return out


def _b64(path: str) -> dict[str, Any]:
    with open(path, "rb") as fh:
        data = base64.standard_b64encode(fh.read()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}


def fmt_ts(t: float) -> str:
    m, s = divmod(max(t, 0.0), 60)
    return f"{int(m):02d}:{s:04.1f}" if abs(s - round(s)) > 1e-6 else f"{int(m):02d}:{int(round(s)):02d}"


class CreativeInspector:
    def __init__(self, ds: Dataset, llm: LLMClient | None, model: str, cache_dir: str):
        self.ds, self.llm, self.model = ds, llm, model
        self.cache_dir = cache_dir
        self.media_dir = os.path.join(cache_dir, "media")
        self.frames_dir = os.path.join(cache_dir, "frames")
        self.checks_dir = os.path.join(cache_dir, "checks")
        for d in (self.media_dir, self.frames_dir, self.checks_dir):
            os.makedirs(d, exist_ok=True)

    # ------------------------------------------------------------------ assets
    def _abs(self, media_path: str) -> str:
        return os.path.join(self.ds.root, media_path)

    def _cache_path(self, media_path: str) -> str:
        return os.path.join(self.media_dir, media_path.replace("/", "__") + ".json")

    @staticmethod
    def assets(media_path: str | None) -> list[str]:
        """An ad's media_path may list several assets (a swipe carousel), one per line, in card order."""
        return [p.strip() for p in (media_path or "").splitlines() if p.strip()]

    def describe_media(self, media_path: str, case_id: str | None = None) -> dict[str, Any] | None:
        paths = self.assets(media_path)
        if not paths:
            return None
        if len(paths) > 1:
            cards = []
            for i, p in enumerate(paths, 1):
                d = self.describe_media(p, case_id)
                cards.append({"card": i, "media_path": p, **({k: v for k, v in (d or {}).items() if k != "media_path"})})
            return {"type": "carousel", "card_count": len(paths), "cards": cards}
        media_path = paths[0]
        cp = self._cache_path(media_path)
        with _lock_for(cp):
            if os.path.exists(cp):
                return json.load(open(cp, encoding="utf-8"))
            if self.llm is None:
                return None
            if media_path.lower().endswith(".mp4"):
                desc = self._describe_video(media_path, case_id)
            else:
                desc = self._describe_image(media_path, case_id)
            desc["media_path"] = media_path
            json.dump(desc, open(cp, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
            return desc

    def _describe_image(self, media_path: str, case_id: str | None) -> dict[str, Any]:
        src = self._abs(media_path)
        img = _image(src, os.path.join(self.frames_dir, media_path.replace("/", "__") + ".w768.jpg"), 768)
        prompt = (
            "You are cataloguing an advertising still for a media-buying team. Describe only what is visible. "
            "Return JSON with keys: summary (1-2 sentences), people (who, count, clothing, pose, expression; [] if none), "
            "product_details (exact products, models, colors/finishes, quantities such as number of cups or items), "
            "setting_background, text_in_image (verbatim strings, in reading order), brand_marks, composition "
            "(framing, what is foreground/background, orientation), notable_details (list of specific checkable details "
            "a reviewer might ask about, e.g. a label, a screen, a visible UI element, an object out of frame)."
        )
        resp = self.llm.create(
            model=self.model, purpose="vision:describe_image", case_id=case_id, max_tokens=8000,
            messages=[{"role": "user", "content": [_b64(img), {"type": "text", "text": prompt}]}],
        )
        out = _as_obj(parse_json(text_of(resp)))
        out["type"] = "image"
        return out

    def _describe_video(self, media_path: str, case_id: str | None) -> dict[str, Any]:
        src = self._abs(media_path)
        dur = _ffprobe_duration(src)
        step = 0.5 if dur <= 16 else 1.0
        times = [round(i * step, 2) for i in range(int(dur / step) + 1) if i * step < dur - 0.05]
        if len(times) > 90:
            step = dur / 90
            times = [round(i * step, 2) for i in range(90)]
        content: list[dict[str, Any]] = [{
            "type": "text",
            "text": f"Frames sampled every {step:g}s from an ad video ({dur:.2f}s long). Each frame is preceded by its timestamp.",
        }]
        base = media_path.replace("/", "__")
        for t in times:
            f = _frame(src, t, os.path.join(self.frames_dir, f"{base}.t{t:07.2f}.w384.jpg"), 384)
            content += [{"type": "text", "text": f"[t={t:.2f}s]"}, _b64(f)]
        content.append({"type": "text", "text": (
            "Build a timeline of this video for a media-buying team. Describe only what is visible. Return JSON with keys: "
            "summary; duration_s; opening_scene (what the first ~2s show); timeline (list of {start, end, visual, "
            "on_screen_text (verbatim), people, product_or_ui}) with times formatted mm:ss.s and contiguous shots merged; "
            "product_first_visible_at; key_message_moments (list of {at, detail}: offers, app screens, selectors, "
            "taglines, CTA cards); end_card; notable_details (specific checkable details such as clothing colors, "
            "objects in or out of frame, device finish, labels on screens). Keep each field concise"
            + (" and merge consecutive frames of the same shot into one timeline entry; at most 25 entries." if dur > 16 else ".")
        )})
        resp = self.llm.create(
            model=self.model, purpose="vision:describe_video", case_id=case_id, max_tokens=24000,
            messages=[{"role": "user", "content": content}],
        )
        out = _as_obj(parse_json(text_of(resp)))
        out["type"] = "video"
        out["duration_s"] = round(dur, 3)
        out["frame_step_s"] = step
        return out

    # ------------------------------------------------------------------ per-ad view
    def ad_view(self, ad_id: str, delivery_id: str | None = None, case_id: str | None = None) -> dict[str, Any]:
        ad = self.ds.ads.get(ad_id)
        if not ad:
            return {"error": f"unknown ad {ad_id}"}
        view: dict[str, Any] = {
            "ad_id": ad_id, "brand": ad["brand"], "ad_source": ad["ad_source"], "ad_copy": ad["ad_copy"],
            "cta": ad["cta"] or None, "media_path": ad["media_path"] or None,
            "format": media_format(ad["media_path"]),
        }
        if ad["media_path"]:
            view["media"] = self.describe_media(ad["media_path"], case_id)
        if delivery_id:
            segs = sorted(self.ds.segments_by_delivery.get(delivery_id, []), key=lambda s: s["segment_start_ms"])
            if segs:
                view["played_window"] = {
                    "delivery_id": delivery_id,
                    "start": fmt_ts(segs[0]["segment_start_ms"] / 1000), "end": fmt_ts(segs[-1]["segment_end_ms"] / 1000),
                    "seconds": round((segs[-1]["segment_end_ms"] - segs[0]["segment_start_ms"]) / 1000, 3),
                    "segment_ids": [s["segment_report_id"] for s in segs],
                }
        return view

    # ------------------------------------------------------------------ requirement checks
    def _contrast_line(self, alt_id: str) -> str | None:
        """Text-only sketch of another ad offered for the same slot (catalog name, format, copy, cached summary)."""
        alt = self.ds.ads.get(alt_id)
        if not alt:
            return None
        paths = self.assets(alt["media_path"])
        summary = ""
        if len(paths) == 1 and os.path.exists(self._cache_path(paths[0])):
            summary = str(json.load(open(self._cache_path(paths[0]), encoding="utf-8")).get("summary") or "")[:300]
        elif len(paths) > 1:
            summary = f"{len(paths)}-card carousel"
        names = ", ".join(os.path.basename(p) for p in paths) or "none"
        return (f"- {alt_id}: asset {names} ({media_format(alt['media_path'])}); caption {json.dumps(alt['ad_copy'])}; "
                f"CTA {json.dumps(alt['cta'] or None)}" + (f"; looks like: {summary}" if summary else ""))

    def check_requirement(self, ad_id: str, requirement: str, delivery_id: str | None = None,
                          case_id: str | None = None, alternatives: list[str] | None = None) -> dict[str, Any]:
        ad = self.ds.ads.get(ad_id)
        if not ad:
            return {"error": f"unknown ad {ad_id}"}
        view = self.ad_view(ad_id, delivery_id, case_id)
        window = view.get("played_window")
        alts = sorted({a for a in alternatives or [] if a != ad_id and a in self.ds.ads})[:6]
        key = hashlib.sha1(json.dumps([ad_id, requirement, window, self.model, CHECK_PROMPT_VERSION, alts]).encode()).hexdigest()[:16]
        cp = os.path.join(self.checks_dir, f"{ad_id}.{key}.json")
        if os.path.exists(cp):
            return json.load(open(cp, encoding="utf-8"))
        if self.llm is None:
            return {"satisfies": None, "explanation": "vision model unavailable"}

        content: list[dict[str, Any]] = []
        paths = self.assets(ad["media_path"])
        media = paths[0] if len(paths) == 1 else ""
        if len(paths) > 1:
            content.append({"type": "text", "text": f"This ad is a {len(paths)}-card swipe carousel; cards follow in order."})
            for i, p in enumerate(paths, 1):
                img = _image(self._abs(p), os.path.join(self.frames_dir, p.replace("/", "__") + ".w768.jpg"), 768)
                content += [{"type": "text", "text": f"[card {i}: {p}]"}, _b64(img)]
        elif media.endswith(".mp4"):
            src = self._abs(media)
            dur = _ffprobe_duration(src)
            start = (window and _secs(window["start"])) or 0.0
            end = min((window and _secs(window["end"])) or dur, dur)
            n = max(2, min(24, int((end - start) / 0.5) + 1))
            times = [round(start + i * (end - start - 0.05) / (n - 1), 2) for i in range(n)]
            content.append({"type": "text", "text": (
                f"Video asset {media} is {dur:.2f}s long. "
                + (f"In this placement only {window['start']}–{window['end']} played ({window['seconds']}s). " if window else
                   "No playback window was reported, so the full video is the delivered footage. ")
                + "Frames from the delivered footage follow, each with its timestamp.")})
            base = media.replace("/", "__")
            for t in times:
                f = _frame(src, t, os.path.join(self.frames_dir, f"{base}.t{t:07.2f}.w512.jpg"), 512)
                content += [{"type": "text", "text": f"[t={t:.2f}s]"}, _b64(f)]
        elif media:
            img = _image(self._abs(media), os.path.join(self.frames_dir, media.replace("/", "__") + ".w768.jpg"), 768)
            content += [{"type": "text", "text": f"Image asset {media}:"}, _b64(img)]
        else:
            content.append({"type": "text", "text": "This ad has no image or video attachment (text only)."})
        content.append({"type": "text", "text": (
            f"Ad {ad_id} caption: {json.dumps(ad['ad_copy'])}\nCTA button: {json.dumps(ad['cta'] or None)}\n\n"
            f"Slot requirement from the signed handoff:\n{requirement}\n\n"
            + (("Other ads offered to the same client (for contrast only; you are judging " + ad_id + "):\n"
                + "\n".join(x for x in (self._contrast_line(a) for a in alts) if x) + "\n"
                "Requirements are written to pick out particular creatives. Read the requirement's specific words (theme, "
                "message, product, location, format such as still or video) and use the contrast to see which details tell "
                "the ads apart: this ad satisfies a label only if it matches those specific words, not merely the topic all "
                "of these ads share. When the words that tell the ads apart point to this ad and the rest of the label "
                "describes something every ad does (e.g. each is a first-session explainer), this ad satisfies it. More "
                "than one ad can satisfy a requirement when each genuinely matches it.\n\n")
               if alts else "")
            + 
            "Decide whether this ad, exactly as delivered (only the footage that played, the attached asset, caption and CTA), "
            "satisfies the creative conditions in the requirement. Be literal: a duration limit applies to the played footage; a "
            "required visual must actually be visible; a required phrase must appear; an excluded element must be absent. "
            "The asset file name is the creative's catalog name, so a requirement that names a creative, render, still or cut "
            "(e.g. 'the views-without-conversions creative') is matched by that name as well as by what is visible. A label "
            "that pairs a theme with a message (e.g. 'football-season first-app-session explainer', 'X wording and storefront "
            "creative', 'Y creative and copy') describes the whole ad: an asset whose catalog name carries the theme satisfies "
            "the visual part unless something visible contradicts it, and the caption or on-screen text can carry the "
            "message, so do not require the image alone to demonstrate what the copy explains. Anything visible that contradicts the label (a different location, address, "
            "product, colour or format) still fails it.\n"
            "Judge only conditions about what the delivered ad shows or says. Conditions the material cannot show (audio or "
            "silence, approvals, budgets, dates, audiences, inventory, other variants, or that the caption, CTA or destination "
            "stay 'unchanged' or 'as served', which the delivered copy is by definition) are not part of the verdict: list them "
            "with met=null. A limit mentioned without a stated value is not a condition. A requirement for a named sequence, "
            "shot, edit or version (and a rule that another named version cannot substitute) asks which version the played "
            "footage is: it is met when the footage is that version, even with neutral linking shots, and fails when the "
            "footage is the excluded version or lacks the required one. Set satisfies=false if any judged "
            "condition fails, true if every judged condition is met or the requirement sets no creative condition, and null "
            "only when a creative condition is too vague to judge from what is shown. Return JSON: {\"satisfies\": true|false|null, "
            "\"conditions\": [{\"condition\": str, \"met\": true|false|null, \"evidence\": str}], \"reference\": "
            "\"the exact timestamp range, image detail, or line of copy that decides it\", \"explanation\": str}"
        )})
        content[-1]["cache_control"] = {"type": "ephemeral"}  # repeat samples re-read the frames from cache

        def sample() -> dict[str, Any]:
            resp = self.llm.create(
                model=self.model, purpose="vision:check_requirement", case_id=case_id, max_tokens=3000,
                messages=[{"role": "user", "content": content}],
            )
            try:
                return _settle_verdict(parse_json(text_of(resp)))
            except Exception:  # keep the raw text for the trace
                return {"satisfies": None, "explanation": text_of(resp)[:800]}

        # Self-consistency: two independent readings; a third breaks a disagreement. The kept reading is one
        # that agrees with the majority, so its evidence matches the verdict.
        samples = [sample(), sample()]
        if samples[0].get("satisfies") is not samples[1].get("satisfies"):
            samples.append(sample())
        votes = [x.get("satisfies") for x in samples]
        verdict = max((True, False, None), key=lambda v: (votes.count(v), v is not None))
        if votes.count(verdict) < 2:  # three different answers
            verdict = None
        out = next((x for x in samples if x.get("satisfies") is verdict), samples[0])
        out["satisfies"] = verdict
        out["votes"] = votes
        out.update({"ad_id": ad_id, "delivery_id": delivery_id, "played_window": window, "requirement": requirement})
        json.dump(out, open(cp, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        return out


def _settle_verdict(out: dict[str, Any]) -> dict[str, Any]:
    """When the model leaves the overall verdict open, settle it from the per-condition results: any failed
    condition fails the ad; otherwise unjudgeable conditions (met=null) do not block a placement whose judged
    conditions all pass. A verdict with nothing judged stays null."""
    if not isinstance(out, dict) or isinstance(out.get("satisfies"), bool):
        return out
    mets = [c.get("met") for c in out.get("conditions") or [] if isinstance(c, dict)]
    if any(m is False for m in mets):
        out["satisfies"], out["settled_from_conditions"] = False, True
    elif any(m is True for m in mets):
        out["satisfies"], out["settled_from_conditions"] = True, True
    return out


def media_format(media_path: str | None) -> str:
    paths = [p for p in (media_path or "").splitlines() if p.strip()]
    if not paths:
        return "text only"
    if len(paths) > 1:
        return f"carousel ({len(paths)} images)"
    return "video" if paths[0].strip().endswith(".mp4") else "image"


def _as_obj(parsed: Any) -> dict[str, Any]:
    if isinstance(parsed, list):
        return {"timeline": parsed}
    return parsed if isinstance(parsed, dict) else {"summary": str(parsed)}


def _secs(ts: str) -> float:
    m, s = ts.split(":")
    return int(m) * 60 + float(s)

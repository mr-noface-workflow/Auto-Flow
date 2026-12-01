import os
import json
import time
import uuid
import base64
import hashlib
import sqlite3
import subprocess
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import List, Optional, Dict

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from apscheduler.schedulers.background import BackgroundScheduler
from google import genai
from google.genai import types

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
MEDIA_DIR = BASE_DIR / "media"
SOURCE_DIR = MEDIA_DIR / "sources"
CLIPS_DIR = MEDIA_DIR / "clips"
COOKIES_PATH = BASE_DIR / "cookies.txt"
DB_PATH = BASE_DIR / "clipflow.db"

SOURCE_DIR.mkdir(parents=True, exist_ok=True)
CLIPS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Auto-Flow Personal AI Automation")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/media", StaticFiles(directory=str(MEDIA_DIR)), name="media")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
PUBLISH_WEBHOOK_URL = os.getenv("PUBLISH_WEBHOOK_URL", "").strip()
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "https://auto-flow-izpx.onrender.com").rstrip("/")
YTDLP_COOKIES_B64 = os.getenv("YTDLP_COOKIES_B64", "").strip()
YTDLP_COOKIES_TXT = os.getenv("YTDLP_COOKIES_TXT", "").strip()


def prepare_cookies_file():
    if COOKIES_PATH.exists():
        try:
            COOKIES_PATH.unlink()
        except Exception:
            pass

    raw_text = ""
    if YTDLP_COOKIES_TXT:
        raw_text = YTDLP_COOKIES_TXT
    elif YTDLP_COOKIES_B64:
        try:
            raw_text = base64.b64decode(YTDLP_COOKIES_B64).decode("utf-8", errors="ignore")
        except Exception as e:
            print(f"[Cookies Decode Error] {e}")

    # Netscape cookies file must have tab-separated lines with domain & path
    valid_lines = []
    for line in raw_text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("# Netscape HTTP Cookie File") or s.startswith("# HTTP Cookie File"):
            valid_lines.append("# Netscape HTTP Cookie File")
            continue
        if s.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) >= 7:
            valid_lines.append("\t".join(parts[:7]))

    if len(valid_lines) >= 2:
        COOKIES_PATH.write_text("\n".join(valid_lines) + "\n", encoding="utf-8")
        print(f"[Cookies] Loaded {len(valid_lines) - 1} valid Netscape cookie entries.")
    elif raw_text:
        print("[Cookies Warning] Invalid Netscape format; skipping cookies.txt to avoid yt-dlp warnings.")


prepare_cookies_file()

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


def get_db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                source_url TEXT NOT NULL,
                status TEXT NOT NULL,
                message TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS clips (
                id TEXT PRIMARY KEY,
                job_id TEXT NOT NULL,
                source_url TEXT NOT NULL,
                start_sec INTEGER NOT NULL,
                end_sec INTEGER NOT NULL,
                viral_score INTEGER NOT NULL,
                title TEXT NOT NULL,
                caption TEXT NOT NULL,
                hashtags TEXT NOT NULL,
                lead_cta TEXT NOT NULL,
                platform_posts TEXT NOT NULL,
                platforms TEXT NOT NULL,
                scheduled_at TEXT NOT NULL,
                video_rel_path TEXT,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS system_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


init_db()


class VideoIngestRequest(BaseModel):
    url: str
    target_clips: int = 12
    interval_hours: int = 6
    platforms: List[str] = ["YouTube Shorts", "Instagram Reels", "TikTok", "Facebook Reels"]


class PlatformPostSpec(BaseModel):
    title: str
    caption: str
    hashtags: List[str]
    cta: str


class PlatformPostsBundle(BaseModel):
    youtube_shorts: PlatformPostSpec
    instagram_reels: PlatformPostSpec
    tiktok: PlatformPostSpec
    facebook_reels: PlatformPostSpec


class GeneratedClipPlan(BaseModel):
    start_sec: int
    end_sec: int
    viral_score: int
    title: str
    caption: str
    hashtags: List[str]
    lead_cta: str
    platform_posts: PlatformPostsBundle


class ClipBatchResponse(BaseModel):
    items: List[GeneratedClipPlan]


class ClipOut(BaseModel):
    id: str
    job_id: str
    source_url: str
    start_sec: int
    end_sec: int
    viral_score: int
    title: str
    caption: str
    hashtags: List[str]
    lead_cta: str
    platform_posts: Dict[str, PlatformPostSpec]
    platforms: List[str]
    scheduled_at: str
    video_url: Optional[str]
    full_video_url: Optional[str]
    status: str


class JobOut(BaseModel):
    id: str
    source_url: str
    status: str
    message: Optional[str]
    created_at: str


class SystemStateOut(BaseModel):
    clips: List[ClipOut]
    active_job: Optional[JobOut]
    needs_new_video_alert: bool
    alert_message: Optional[str]


def send_telegram_alert(text: str):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        httpx.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": text},
            timeout=10,
        )
    except Exception as e:
        print(f"[Telegram Alert Error] {e}")


def trigger_publish_webhook(clip_row: sqlite3.Row):
    if not PUBLISH_WEBHOOK_URL:
        return
    try:
        rel_path = clip_row["video_rel_path"]
        full_url = f"{PUBLIC_BASE_URL}{rel_path}" if rel_path else None
        payload = {
            "clip_id": clip_row["id"],
            "source_url": clip_row["source_url"],
            "title": clip_row["title"],
            "caption": clip_row["caption"],
            "hashtags": json.loads(clip_row["hashtags"]),
            "lead_cta": clip_row["lead_cta"],
            "platform_posts": json.loads(clip_row["platform_posts"]),
            "platforms": json.loads(clip_row["platforms"]),
            "video_rel_path": rel_path,
            "full_video_url": full_url,
            "published_at": datetime.now(timezone.utc).isoformat(),
        }
        httpx.post(PUBLISH_WEBHOOK_URL, json=payload, timeout=20)
    except Exception as e:
        print(f"[Publish Webhook Error] {e}")


def download_source_video(url: str, job_id: str) -> Optional[Path]:
    out_template = str(SOURCE_DIR / f"{job_id}.%(ext)s")
    clients_to_try = [
        "default",
        "ios",
        "android",
        "tv_embedded,web",
    ]

    for client_arg in clients_to_try:
        cmd = [
            "yt-dlp",
            "--no-playlist",
            "--no-warnings",
            "--force-ipv4",
            "-f",
            "bv*[height<=1080]+ba/b[height<=1080]/b",
            "--merge-output-format",
            "mp4",
            "-o",
            out_template,
        ]
        if client_arg != "default":
            cmd.extend(["--extractor-args", f"youtube:player_client={client_arg}"])
        if COOKIES_PATH.exists():
            cmd.extend(["--cookies", str(COOKIES_PATH)])
        cmd.append(url)

        try:
            res = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=240,
            )
            if res.returncode == 0:
                expected = SOURCE_DIR / f"{job_id}.mp4"
                if expected.exists():
                    return expected
                matches = list(SOURCE_DIR.glob(f"{job_id}.*"))
                if matches:
                    return matches[0]
            else:
                err_tail = (res.stderr or "")[-250:].strip()
                print(f"[yt-dlp client={client_arg} failed] {err_tail}")
        except Exception as e:
            print(f"[yt-dlp client={client_arg} exception] {e}")

    return None


def get_video_duration(source_mp4: Optional[Path]) -> int:
    if not source_mp4 or not source_mp4.exists():
        return 1800
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(source_mp4),
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, timeout=30).decode().strip()
        return max(60, int(float(out)))
    except Exception:
        return 1800


def cut_vertical_clip(source_mp4: Path, start_sec: int, end_sec: int, clip_id: str) -> Optional[str]:
    duration = max(15, min(90, end_sec - start_sec))
    output_mp4 = CLIPS_DIR / f"{clip_id}.mp4"
    vf_filter = "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920"
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        str(max(0, start_sec)),
        "-i",
        str(source_mp4),
        "-t",
        str(duration),
        "-vf",
        vf_filter,
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "25",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        str(output_mp4),
    ]
    try:
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=180,
        )
        if output_mp4.exists():
            return f"/media/clips/{clip_id}.mp4"
    except Exception as e:
        print(f"[FFmpeg Error] {e}")
    return None


def build_smart_local_bundle(url: str, index: int, start_s: int, end_s: int) -> PlatformPostsBundle:
    url_hash = hashlib.md5(url.encode("utf-8")).hexdigest()[:6].upper()
    angles = [
        (
            f"[{url_hash}] সবচেয়ে বড় ভুলটা কোথায় হয়?",
            "যে পয়েন্টটা অধিকাংশ মানুষ মিস করেন, সেটা এখানে পরিষ্কার করা হয়েছে।",
            ["#shorts", "#youtubeshorts", "#viralshorts", "#mistakes", "#tips"],
            ["#reels", "#reelsinstagram", "#viralreels", "#growthmindset", "#tips"],
            ["#tiktok", "#fyp", "#viral", "#learnontiktok", "#mistake"],
            ["#facebookreels", "#reels", "#viral", "#bangla", "#tips"],
        ),
        (
            f"[{url_hash}] ১ মিনিটে আসল সারমর্ম",
            "পুরো আলোচনা থেকে সবচেয়ে কার্যকরী অংশটি আলাদা করে তুলে ধরা হলো।",
            ["#shorts", "#youtubeshorts", "#summary", "#keytakeaway", "#insights"],
            ["#reels", "#reelsinstagram", "#viralreels", "#summary", "#value"],
            ["#tiktok", "#fyp", "#viral", "#storytime", "#clips"],
            ["#facebookreels", "#reels", "#viral", "#bangladesh", "#insight"],
        ),
        (
            f"[{url_hash}] কীভাবে দ্রুত ফলাফল পাবেন?",
            "বাস্তবে প্রয়োগ করার মতো সরাসরি একটি ধাপ এখানে দেখানো হয়েছে।",
            ["#shorts", "#youtubeshorts", "#howto", "#productivity", "#growth"],
            ["#reels", "#reelsinstagram", "#viralreels", "#productivity", "#creators"],
            ["#tiktok", "#fyp", "#viral", "#howto", "#hacks"],
            ["#facebookreels", "#reels", "#viral", "#bangla", "#howto"],
        ),
        (
            f"[{url_hash}] এই কথাটা আগে জানলে সময় বাঁচত",
            "অভিজ্ঞতা ও বিশ্লেষণ থেকে নেওয়া একটি গুরুত্বপূর্ণ শিক্ষা।",
            ["#shorts", "#youtubeshorts", "#lesson", "#mindset", "#viral"],
            ["#reels", "#reelsinstagram", "#viralreels", "#mindset", "#reelsvideo"],
            ["#tiktok", "#fyp", "#viral", "#wisdom", "#fypシ"],
            ["#facebookreels", "#reels", "#viral", "#bangla", "#mindset"],
        ),
    ]
    hook, body, yt_tags, ig_tags, tt_tags, fb_tags = angles[index % len(angles)]
    yt_cta = "Subscribe for more high-signal clips."
    ig_cta = "Save this reel & share with someone who needs it."
    tt_cta = "Follow for daily short breakdowns."
    fb_cta = "কমেন্টে আপনার মতামত জানান ও শেয়ার করুন।"

    return PlatformPostsBundle(
        youtube_shorts=PlatformPostSpec(
            title=f"{hook} ({start_s}s–{end_s}s) #shorts",
            caption=f"{body}\n\n{yt_cta}",
            hashtags=yt_tags,
            cta=yt_cta,
        ),
        instagram_reels=PlatformPostSpec(
            title=hook,
            caption=f"{hook}\n\n{body}\n\n{ig_cta}",
            hashtags=ig_tags,
            cta=ig_cta,
        ),
        tiktok=PlatformPostSpec(
            title=hook[:65],
            caption=f"{hook} — {body} {tt_cta}",
            hashtags=tt_tags,
            cta=tt_cta,
        ),
        facebook_reels=PlatformPostSpec(
            title=hook,
            caption=f"{hook}\n\n{body}\n\n{fb_cta}",
            hashtags=fb_tags,
            cta=fb_cta,
        ),
    )


def plan_clips_with_groq(url: str, count: int, total_duration: int) -> Optional[List[GeneratedClipPlan]]:
    if not GROQ_API_KEY:
        return None
    prompt = f"""
    Return ONLY valid JSON with key "items" containing {count} clip objects for video {url} (duration {total_duration}s).
    Each object must have: start_sec (int), end_sec (int), viral_score (int), title (str), caption (str),
    hashtags (list of 5 strings), lead_cta (str), and platform_posts with keys youtube_shorts, instagram_reels,
    tiktok, facebook_reels—each having title, caption, hashtags (list of 5 strings), cta.
    Make each clip unique.
    """
    try:
        resp = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": GROQ_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.7,
                "response_format": {"type": "json_object"},
            },
            timeout=45,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        parsed = ClipBatchResponse.model_validate_json(content)
        if parsed.items:
            return parsed.items
    except Exception as e:
        print(f"[Groq Fallback Error] {e}")
    return None


def plan_clips_with_ai(url: str, count: int, total_duration: int) -> List[GeneratedClipPlan]:
    safe_count = max(1, min(25, count))
    step = max(30, (max(90, total_duration) - 60) // safe_count)

    fallback_items: List[GeneratedClipPlan] = []
    for i in range(safe_count):
        start_s = min(max(0, total_duration - 45), max(0, i * step))
        end_s = min(total_duration, max(start_s + 30, start_s + 45))
        bundle = build_smart_local_bundle(url, i, start_s, end_s)
        fallback_items.append(
            GeneratedClipPlan(
                start_sec=start_s,
                end_sec=end_s,
                viral_score=max(70, 96 - i),
                title=bundle.youtube_shorts.title,
                caption=bundle.instagram_reels.caption,
                hashtags=bundle.instagram_reels.hashtags,
                lead_cta=bundle.instagram_reels.cta,
                platform_posts=bundle,
            )
        )

    if client and GEMINI_MODEL:
        prompt = f"""
        Analyze this video URL: {url} (approx {total_duration} seconds).
        Create {safe_count} distinct vertical short clip plans (30-60s each) with tailored copy for
        youtube_shorts, instagram_reels, tiktok, and facebook_reels.
        """
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=ClipBatchResponse,
                    ),
                )
                parsed = ClipBatchResponse.model_validate_json(response.text)
                if parsed.items:
                    return parsed.items
            except Exception as e:
                print(f"[Gemini Retry {attempt + 1}] {e}")
                time.sleep(1.5)

    groq_items = plan_clips_with_groq(url, safe_count, total_duration)
    if groq_items:
        return groq_items

    return fallback_items


def process_video_pipeline(job_id: str, req: VideoIngestRequest):
    conn = get_db()
    try:
        conn.execute(
            "UPDATE jobs SET status = ?, message = ? WHERE id = ?",
            ("processing", "ভিডিও ডাউনলোড হচ্ছে...", job_id),
        )
        conn.commit()

        source_mp4 = download_source_video(req.url, job_id)
        total_duration = get_video_duration(source_mp4)

        conn.execute(
            "UPDATE jobs SET message = ? WHERE id = ?",
            ("প্ল্যাটফর্ম অনুযায়ী টাইটেল, ক্যাপশন, হ্যাসট্যাগ ও CTA তৈরি হচ্ছে...", job_id),
        )
        conn.commit()

        plans = plan_clips_with_ai(req.url, req.target_clips, total_duration)
        sorted_plans = sorted(plans, key=lambda x: x.viral_score, reverse=True)

        base_time = datetime.now(timezone.utc) + timedelta(minutes=15)
        rendered_count = 0

        for idx, plan in enumerate(sorted_plans):
            clip_id = str(uuid.uuid4())[:8]
            conn.execute(
                "UPDATE jobs SET message = ? WHERE id = ?",
                (f"রিলস কাটিং ও 9:16 রেন্ডারিং ({idx + 1}/{len(sorted_plans)})...", job_id),
            )
            conn.commit()

            start_s = max(0, min(plan.start_sec, max(0, total_duration - 20)))
            end_s = max(start_s + 20, min(plan.end_sec, total_duration))

            video_rel_path = None
            if source_mp4 and source_mp4.exists():
                video_rel_path = cut_vertical_clip(source_mp4, start_s, end_s, clip_id)
                if video_rel_path:
                    rendered_count += 1

            scheduled_at = (base_time + timedelta(hours=idx * max(1, req.interval_hours))).isoformat()

            conn.execute(
                """
                INSERT INTO clips (
                    id, job_id, source_url, start_sec, end_sec, viral_score,
                    title, caption, hashtags, lead_cta, platform_posts, platforms,
                    scheduled_at, video_rel_path, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clip_id,
                    job_id,
                    req.url,
                    start_s,
                    end_s,
                    plan.viral_score,
                    plan.title,
                    plan.caption,
                    json.dumps(plan.hashtags),
                    plan.lead_cta,
                    plan.platform_posts.model_dump_json(),
                    json.dumps(req.platforms),
                    scheduled_at,
                    video_rel_path,
                    "scheduled",
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()

        if source_mp4 and source_mp4.exists():
            try:
                source_mp4.unlink()
            except Exception:
                pass

        conn.execute(
            "INSERT OR REPLACE INTO system_meta (key, value) VALUES ('empty_alert_sent', '0')"
        )

        if source_mp4 is None:
            final_msg = (
                f"{len(sorted_plans)}টি ক্লিপ ও ক্যাপশন রেডি (YouTube সার্ভার থেকে ভিডিও নামেনি—সরাসরি MP4/অন্য লিংক দিয়ে ভিডিও কাটিং টেস্ট করতে পারেন)।"
            )
        else:
            final_msg = f"সফলভাবে {rendered_count}টি 9:16 রিলস/শর্টস ও প্ল্যাটফর্ম কন্টেন্ট রেডি!"

        conn.execute(
            "UPDATE jobs SET status = ?, message = ? WHERE id = ?",
            ("completed", final_msg, job_id),
        )
        conn.commit()
    except Exception as e:
        print(f"[Pipeline Error] {e}")
        conn.execute(
            "UPDATE jobs SET status = ?, message = ? WHERE id = ?",
            ("failed", f"ত্রুটি: {str(e)}", job_id),
        )
        conn.commit()
    finally:
        conn.close()


def scheduled_publisher_tick():
    conn = get_db()
    try:
        now_iso = datetime.now(timezone.utc).isoformat()
        due_clips = conn.execute(
            "SELECT * FROM clips WHERE status = 'scheduled' AND scheduled_at <= ?",
            (now_iso,),
        ).fetchall()

        for row in due_clips:
            trigger_publish_webhook(row)
            conn.execute("UPDATE clips SET status = 'published' WHERE id = ?", (row["id"],))
        conn.commit()

        total_clips = conn.execute("SELECT COUNT(*) AS cnt FROM clips").fetchone()["cnt"]
        remaining = conn.execute(
            "SELECT COUNT(*) AS cnt FROM clips WHERE status = 'scheduled'"
        ).fetchone()["cnt"]

        if total_clips > 0 and remaining == 0:
            meta = conn.execute(
                "SELECT value FROM system_meta WHERE key = 'empty_alert_sent'"
            ).fetchone()
            if not meta or meta["value"] != "1":
                send_telegram_alert(
                    "🔔 Auto-Flow Alert: সব রিলস/শর্টস পোস্ট শেষ! নতুন ভিডিও বা পডকাস্টের লিংক পেস্ট করুন।"
                )
                conn.execute(
                    "INSERT OR REPLACE INTO system_meta (key, value) VALUES ('empty_alert_sent', '1')"
                )
                conn.commit()
    finally:
        conn.close()


scheduler = BackgroundScheduler()
scheduler.add_job(scheduled_publisher_tick, "interval", seconds=30)
scheduler.start()


@app.get("/")
def root():
    return {"service": "Auto-Flow Backend", "status": "ok"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/state", response_model=SystemStateOut)
def get_state():
    conn = get_db()
    try:
        rows = conn.execute("SELECT * FROM clips ORDER BY created_at DESC, viral_score DESC").fetchall()
        job_row = conn.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT 1").fetchone()

        clips_out = []
        for r in rows:
            rel_path = r["video_rel_path"]
            full_url = f"{PUBLIC_BASE_URL}{rel_path}" if rel_path else None
            raw_posts = json.loads(r["platform_posts"]) if r["platform_posts"] else {}
            clips_out.append(
                ClipOut(
                    id=r["id"],
                    job_id=r["job_id"],
                    source_url=r["source_url"],
                    start_sec=r["start_sec"],
                    end_sec=r["end_sec"],
                    viral_score=r["viral_score"],
                    title=r["title"],
                    caption=r["caption"],
                    hashtags=json.loads(r["hashtags"]),
                    lead_cta=r["lead_cta"],
                    platform_posts=raw_posts,
                    platforms=json.loads(r["platforms"]),
                    scheduled_at=r["scheduled_at"],
                    video_url=rel_path,
                    full_video_url=full_url,
                    status=r["status"],
                )
            )

        active_job = (
            JobOut(
                id=job_row["id"],
                source_url=job_row["source_url"],
                status=job_row["status"],
                message=job_row["message"],
                created_at=job_row["created_at"],
            )
            if job_row
            else None
        )

        scheduled_count = sum(1 for c in clips_out if c.status == "scheduled")
        is_processing = active_job is not None and active_job.status in ("queued", "processing")
        needs_alert = (len(clips_out) == 0 or scheduled_count == 0) and not is_processing

        alert_msg = (
            "সব শর্টস/রিলস শেষ হয়ে গেছে! নতুন ট্রেন্ডিং ইউটিউব ভিডিও বা পডকাস্টের লিংক পেস্ট করুন।"
            if needs_alert
            else None
        )

        return SystemStateOut(
            clips=clips_out,
            active_job=active_job,
            needs_new_video_alert=needs_alert,
            alert_message=alert_msg,
        )
    finally:
        conn.close()


@app.post("/api/ingest")
def ingest_video(req: VideoIngestRequest, background_tasks: BackgroundTasks):
    if not req.url.strip():
        raise HTTPException(status_code=400, detail="একটি বৈধ YouTube বা পডকাস্ট লিংক দিন।")

    job_id = str(uuid.uuid4())[:8]
    conn = get_db()
    try:
        conn.execute(
            "INSERT INTO jobs (id, source_url, status, message, created_at) VALUES (?, ?, ?, ?, ?)",
            (
                job_id,
                req.url.strip(),
                "queued",
                "কিউতে যুক্ত হয়েছে, প্রসেসিং শুরু হচ্ছে...",
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()
    finally:
        conn.close()

    background_tasks.add_task(process_video_pipeline, job_id, req)
    return {"job_id": job_id, "status": "queued"}


@app.post("/api/clips/{clip_id}/publish-now")
def publish_now(clip_id: str):
    conn = get_db()
    try:
        row = conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="ক্লিপ পাওয়া যায়নি।")
        trigger_publish_webhook(row)
        conn.execute("UPDATE clips SET status = 'published' WHERE id = ?", (clip_id,))
        conn.commit()
        return {"ok": True}
    finally:
        conn.close()


@app.delete("/api/clips/{clip_id}")
def delete_clip(clip_id: str):
    conn = get_db()
    try:
        conn.execute("DELETE FROM clips WHERE id = ?", (clip_id,))
        conn.commit()
        return {"ok": True}
    finally:
        conn.close()

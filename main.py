import os
import json
import uuid
import math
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
from PIL import Image, ImageDraw, ImageFont

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
MEDIA_DIR = BASE_DIR / "media"
SCENES_DIR = MEDIA_DIR / "scenes"
CLIPS_DIR = MEDIA_DIR / "clips"
DB_PATH = BASE_DIR / "clipflow.db"

SCENES_DIR.mkdir(parents=True, exist_ok=True)
CLIPS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Auto-Flow Animated Story Studio")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/media", StaticFiles(directory=str(MEDIA_DIR)), name="media")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
PUBLISH_WEBHOOK_URL = os.getenv("PUBLISH_WEBHOOK_URL", "").strip()
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "https://auto-flow-izpx.onrender.com").rstrip("/")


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
    url: str  # এখানে এখন টপিক বা উপদেশমূলক কথাও আসবে
    target_clips: int = 1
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


class StoryScene(BaseModel):
    narration: str
    character_mood: str = "thoughtful"
    duration_sec: int = 12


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


def generate_story_scenes(prompt_text: str, total_target_sec: int = 75) -> List[StoryScene]:
    clean_prompt = prompt_text.strip()
    scene_count = 6
    each_sec = max(10, min(15, total_target_sec // scene_count))

    if GROQ_API_KEY:
        try:
            sys_msg = (
                "You create short animated story scripts (about 70-90 seconds total across 6 scenes) "
                "from a topic or moral/advice quote. Return JSON with key 'scenes', where each item has "
                "'narration' (concise 1-2 sentences matching the user's language) and 'character_mood' "
                "(e.g. curious, focused, surprised, wise, hopeful)."
            )
            resp = httpx.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": GROQ_MODEL,
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": f"Topic or advice: {clean_prompt}"},
                    ],
                    "temperature": 0.7,
                    "response_format": {"type": "json_object"},
                },
                timeout=35,
            )
            resp.raise_for_status()
            data = json.loads(resp.json()["choices"][0]["message"]["content"])
            raw_scenes = data.get("scenes") or []
            parsed = []
            for s in raw_scenes[:8]:
                nar = str(s.get("narration") or "").strip()
                if nar:
                    parsed.append(
                        StoryScene(
                            narration=nar,
                            character_mood=str(s.get("character_mood") or "wise"),
                            duration_sec=each_sec,
                        )
                    )
            if len(parsed) >= 4:
                return parsed
        except Exception as e:
            print(f"[Groq Story Error] {e}")

    # ফ্রি অফলাইন/লোকাল গল্প জেনারেটর (কোনো API না থাকলেও কাজ করবে)
    templates = [
        ("curious", f"আজকের বিষয়: {clean_prompt} — চলুন এক ছোট গল্পে এর আসল অর্থ বুঝে নিই।"),
        ("focused", "একদিন এক তরুণ নিজের লক্ষ্য নিয়ে খুব দ্বিধায় ছিল; সে মনে করত সবকিছু একসাথে ঠিক করতে হবে।"),
        ("surprised", "হঠাৎ সে বুঝতে পারল, বড় পরিবর্তনের শুরু হয় ছোট একটি ধাপ ও ধৈর্য থেকে।"),
        ("thoughtful", "যখন সে তাড়াহুড়ো না করে প্রতিদিন একটু একটু করে এগোতে শুরু করল, তখনই পথ পরিষ্কার হলো।"),
        ("wise", f"মূল কথা হলো: {clean_prompt} — কথায় নয়, প্রতিদিনের অভ্যাসে এর প্রমাণ থাকে।"),
        ("hopeful", "আপনিও আজই ছোট একটি পদক্ষেপ নিন—একটু একটু করেই বড় গল্প তৈরি হয়।"),
    ]
    return [
        StoryScene(narration=txt, character_mood=mood, duration_sec=each_sec)
        for mood, txt in templates
    ]


def load_font(size: int):
    candidates = [
        "/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def wrap_lines(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> List[str]:
    words = text.split()
    if not words:
        return [text]
    lines = []
    cur = words[0]
    for w in words[1:]:
        test = f"{cur} {w}"
        bbox = draw.textbbox((0, 0), test, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            cur = test
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def render_cartoon_scene_image(
    scene: StoryScene,
    scene_idx: int,
    total_scenes: int,
    topic_label: str,
    out_path: Path,
):
    w, h = 1080, 1920
    palettes = [
        ((15, 23, 42), (56, 189, 248), (30, 41, 59)),
        ((24, 24, 27), (250, 204, 21), (39, 39, 42)),
        ((20, 30, 27), (52, 211, 153), (26, 46, 39)),
        ((30, 20, 42), (192, 132, 252), (46, 30, 62)),
    ]
    bg_col, accent_col, card_col = palettes[scene_idx % len(palettes)]

    img = Image.new("RGB", (w, h), bg_col)
    draw = ImageDraw.Draw(img)

    # ডেকোরেটিভ কার্টুন ব্যাকগ্রাউন্ড সার্কেল ও গ্রিড অ্যাকসেন্ট
    draw.ellipse((-180, -180, 520, 520), fill=card_col, outline=accent_col, width=4)
    draw.ellipse((620, 1380, 1320, 2080), fill=card_col, outline=accent_col, width=4)

    font_small = load_font(30)
    font_title = load_font(42)
    font_body = load_font(46)

    # টপ ব্যাজ
    draw.rounded_rectangle((70, 90, w - 70, 175), radius=28, fill=card_col, outline=accent_col, width=3)
    draw.text(
        (105, 114),
        f"SCENE {scene_idx + 1}/{total_scenes}  •  {scene.character_mood.upper()}",
        fill=accent_col,
        font=font_small,
    )

    # সরল কার্টুন ক্যারেক্টার ইলাস্ট্রেশন (মাথা, চোখ, এক্সপ্রেশন, বডি)
    cx, cy = w // 2, 660
    # গ্লো রিং
    draw.ellipse((cx - 210, cy - 210, cx + 210, cy + 210), outline=accent_col, width=5)
    # বডি
    draw.rounded_rectangle((cx - 150, cy + 120, cx + 150, cy + 360), radius=70, fill=card_col, outline=accent_col, width=5)
    # মাথা
    draw.ellipse((cx - 135, cy - 135, cx + 135, cy + 135), fill=(254, 215, 170), outline=(30, 41, 59), width=6)
    # চুল/টুপি
    draw.pieslice((cx - 140, cy - 150, cx + 140, cy + 20), start=180, end=360, fill=accent_col)
    # চোখ
    draw.ellipse((cx - 65, cy - 25, cx - 25, cy + 15), fill=(15, 23, 42))
    draw.ellipse((cx + 25, cy - 25, cx + 65, cy + 15), fill=(15, 23, 42))
    # মুখের অভিব্যক্তি
    if scene.character_mood in ("hopeful", "wise"):
        draw.arc((cx - 45, cy + 20, cx + 45, cy + 75), start=10, end=170, fill=(15, 23, 42), width=6)
    elif scene.character_mood == "surprised":
        draw.ellipse((cx - 22, cy + 32, cx + 22, cy + 76), outline=(15, 23, 42), width=5)
    else:
        draw.line((cx - 35, cy + 50, cx + 35, cy + 50), fill=(15, 23, 42), width=6)

    # নিচের ডায়ালগ/গল্পের কার্ড
    box_top = 1120
    box_bottom = 1660
    draw.rounded_rectangle((70, box_top, w - 70, box_bottom), radius=36, fill=card_col, outline=accent_col, width=4)

    wrapped = wrap_lines(draw, scene.narration, font_body, w - 220)
    y_cursor = box_top + 60
    for line in wrapped[:6]:
        draw.text((120, y_cursor), line, fill=(248, 250, 252), font=font_body)
        y_cursor += 72

    # টপিক ফুটার
    topic_lines = wrap_lines(draw, f"Topic: {topic_label}", font_small, w - 160)
    if topic_lines:
        draw.text((90, 1720), topic_lines[0][:65], fill=(148, 163, 184), font=font_small)

    img.save(out_path, "PNG")


def build_animated_story_video(scenes: List[StoryScene], topic_label: str, clip_id: str) -> Optional[str]:
    job_scene_dir = SCENES_DIR / clip_id
    job_scene_dir.mkdir(parents=True, exist_ok=True)
    seg_files: List[Path] = []

    try:
        total_s = len(scenes)
        for idx, sc in enumerate(scenes):
            img_path = job_scene_dir / f"scene_{idx}.png"
            seg_path = job_scene_dir / f"seg_{idx}.mp4"
            render_cartoon_scene_image(sc, idx, total_s, topic_label, img_path)

            dur = max(6, min(20, sc.duration_sec))
            # হালকা জুম-ইন অ্যানিমেশনসহ দৃশ্য তৈরি
            zoom_expr = "min(zoom+0.0008,1.12)"
            vf = (
                f"zoompan=z='{zoom_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                f"d={dur * 25}:s=1080x1920:fps=25,format=yuv420p"
            )
            cmd = [
                "ffmpeg",
                "-y",
                "-loop",
                "1",
                "-i",
                str(img_path),
                "-f",
                "lavfi",
                "-i",
                "anullsrc=channel_layout=stereo:sample_rate=44100",
                "-t",
                str(dur),
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "26",
                "-c:a",
                "aac",
                "-b:a",
                "96k",
                "-shortest",
                str(seg_path),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
            if seg_path.exists():
                seg_files.append(seg_path)

        if not seg_files:
            return None

        concat_list = job_scene_dir / "list.txt"
        concat_list.write_text(
            "\n".join([f"file '{p.resolve()}'" for p in seg_files]) + "\n",
            encoding="utf-8",
        )

        final_mp4 = CLIPS_DIR / f"{clip_id}.mp4"
        concat_cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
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
            str(final_mp4),
        ]
        subprocess.run(concat_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
        if final_mp4.exists() and final_mp4.stat().st_size > 5000:
            return f"/media/clips/{clip_id}.mp4"
    except Exception as e:
        print(f"[Animated Video Render Error] {e}")
    finally:
        for p in job_scene_dir.glob("*"):
            try:
                p.unlink()
            except Exception:
                pass
        try:
            job_scene_dir.rmdir()
        except Exception:
            pass

    return None


def build_platform_bundle(topic_text: str, scenes: List[StoryScene], index: int) -> PlatformPostsBundle:
    short_topic = topic_text.strip()[:70]
    first_line = scenes[0].narration if scenes else short_topic
    moral_line = scenes[-2].narration if len(scenes) >= 2 else short_topic
    cta_default = "এই বার্তাটি কেমন লাগল কমেন্টে জানান এবং প্রয়োজনীয় মানুষের সাথে শেয়ার করুন।"

    return PlatformPostsBundle(
        youtube_shorts=PlatformPostSpec(
            title=f"{short_topic} | Animated Story #{index + 1} #shorts",
            caption=f"{first_line}\n\n{moral_line}\n\n{cta_default}",
            hashtags=["#shorts", "#animation", "#story", "#motivation", "#bangla"],
            cta=cta_default,
        ),
        instagram_reels=PlatformPostSpec(
            title=short_topic,
            caption=f"✨ {short_topic}\n\n{moral_line}\n\n{cta_default}",
            hashtags=["#reels", "#animatedstory", "#reelsinstagram", "#mindset", "#storytime"],
            cta=cta_default,
        ),
        tiktok=PlatformPostSpec(
            title=short_topic[:65],
            caption=f"{short_topic} — {moral_line} {cta_default}",
            hashtags=["#tiktok", "#fyp", "#animation", "#storytime", "#viral"],
            cta=cta_default,
        ),
        facebook_reels=PlatformPostSpec(
            title=short_topic,
            caption=f"🎬 {short_topic}\n\n{moral_line}\n\n{cta_default}",
            hashtags=["#facebookreels", "#reels", "#story", "#bangladesh", "#motivation"],
            cta=cta_default,
        ),
    )


def process_story_pipeline(job_id: str, req: VideoIngestRequest):
    conn = get_db()
    try:
        prompt_text = req.url.strip()
        conn.execute(
            "UPDATE jobs SET status = ?, message = ? WHERE id = ?",
            ("processing", "টপিক/উপদেশ থেকে অ্যানিমেটেড গল্পের দৃশ্য তৈরি হচ্ছে...", job_id),
        )
        conn.commit()

        scenes = generate_story_scenes(prompt_text, total_target_sec=75)
        total_dur = sum(max(6, min(20, s.duration_sec)) for s in scenes)

        clip_count = max(1, min(3, req.target_clips if req.target_clips <= 3 else 1))
        base_time = datetime.now(timezone.utc) + timedelta(minutes=10)
        created_count = 0

        for idx in range(clip_count):
            clip_id = str(uuid.uuid4())[:8]
            conn.execute(
                "UPDATE jobs SET message = ? WHERE id = ?",
                (f"কার্টুন/অ্যানিমেশন দৃশ্য ও 9:16 ভিডিও রেন্ডার হচ্ছে ({idx + 1}/{clip_count})...", job_id),
            )
            conn.commit()

            video_rel_path = build_animated_story_video(scenes, prompt_text, clip_id)
            if video_rel_path:
                created_count += 1

            bundle = build_platform_bundle(prompt_text, scenes, idx)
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
                    prompt_text,
                    0,
                    total_dur,
                    max(75, 95 - idx),
                    bundle.youtube_shorts.title,
                    bundle.instagram_reels.caption,
                    json.dumps(bundle.instagram_reels.hashtags),
                    bundle.instagram_reels.cta,
                    bundle.model_dump_json(),
                    json.dumps(req.platforms),
                    scheduled_at,
                    video_rel_path,
                    "scheduled",
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()

        conn.execute(
            "INSERT OR REPLACE INTO system_meta (key, value) VALUES ('empty_alert_sent', '0')"
        )
        msg = f"সফলভাবে {created_count}টি অ্যানিমেটেড গল্পের ভিডিও তৈরি হয়েছে! প্লেয়ারে চালিয়ে দেখুন।"
        conn.execute(
            "UPDATE jobs SET status = ?, message = ? WHERE id = ?",
            ("completed", msg, job_id),
        )
        conn.commit()
    except Exception as e:
        print(f"[Story Pipeline Error] {e}")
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
                    "🔔 Auto-Flow Alert: সব অ্যানিমেটেড ভিডিও পোস্ট শেষ! নতুন টপিক বা উপদেশ লিখুন।"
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
    return {"service": "Auto-Flow Animated Studio", "status": "ok"}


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
            "সব ভিডিও শেষ হয়ে গেছে! নতুন কোনো টপিক বা উপদেশমূলক কথা লিখে Run Auto চাপুন।"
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
        raise HTTPException(status_code=400, detail="একটি টপিক বা উপদেশমূলক কথা লিখুন।")

    job_id = str(uuid.uuid4())[:8]
    conn = get_db()
    try:
        conn.execute(
            "INSERT INTO jobs (id, source_url, status, message, created_at) VALUES (?, ?, ?, ?, ?)",
            (
                job_id,
                req.url.strip(),
                "queued",
                "কিউতে যুক্ত হয়েছে, অ্যানিমেশন গল্প তৈরি শুরু হচ্ছে...",
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()
    finally:
        conn.close()

    background_tasks.add_task(process_story_pipeline, job_id, req)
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

import os
import glob
import shutil
import subprocess
import logging
import yt_dlp
from pytubefix import YouTube as PytubeYouTube

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

COMMON_YDL_OPTS_BASE = {
    'quiet': True,
    'no_warnings': True,
    'noplaylist': True,
    'http_headers': {
        'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0 Safari/537.36',
        'Referer': 'https://www.youtube.com/'
    },
    'nocheckcertificate': True,
    'geo_bypass': True,
    'source_address': '0.0.0.0',
    'allow_unplayable_formats': True,
    'ignoreerrors': True,
    'nooverwrites': False,
}

def _find_downloaded_file(prefix_path_without_ext):
    dirname = os.path.dirname(prefix_path_without_ext) or "."
    prefix = os.path.basename(prefix_path_without_ext)
    pattern = os.path.join(dirname, prefix + ".*")
    return glob.glob(pattern)

def _remux_to_mp4_if_needed(src_path, dst_path):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [ffmpeg, "-y", "-i", src_path, "-c", "copy", dst_path]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode == 0 and os.path.exists(dst_path):
            try:
                os.remove(src_path)
            except Exception:
                pass
            return True
        else:
            logger.warning("ffmpeg remux failed (%s): %s", proc.returncode, proc.stderr.decode("utf-8", errors="ignore"))
    try:
        os.replace(src_path, dst_path)
        return True
    except Exception as e:
        logger.exception("Could not move downloaded file: %s", e)
        return False

def is_youtube_live(url, timeout=10):
    if yt_dlp is None:
        logger.warning("yt_dlp not installed; is_youtube_live returns False")
        return False

    extractor_variants = [
        {'extractor_args': {'youtube': 'player_client=android,web'}},
        {'extractor_args': {'youtube': 'player_client=web'}},
        {'extractor_args': {'youtube': 'player_client=android'}},
    ]

    for extra in extractor_variants:
        opts = COMMON_YDL_OPTS_BASE.copy()
        opts.update(extra)
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=False)
                if not info:
                    continue
                return bool(info.get('is_live', False) or info.get('live_status') == 'is_live')
        except Exception as e:
            logger.debug("is_youtube_live attempt failed with extractor_args=%s: %s", extra.get('extractor_args'), e)
            continue
    return False

def get_stream_url(url):
    if yt_dlp is None:
        logger.warning("yt_dlp not installed; get_stream_url returns None")
        return None
    
    format_string = 'bestvideo[ext=mp4][vcodec!*=av01]+bestaudio[ext=m4a]/best[ext=mp4][vcodec!*=av01]'

    extractor_variants = [
        {'extractor_args': {'youtube': 'player_client=android,web'}},
        {'extractor_args': {'youtube': 'player_client=web'}},
        {'extractor_args': {'youtube': 'player_client=android'}},
    ]

    for extra in extractor_variants:
        opts = COMMON_YDL_OPTS_BASE.copy()
        opts.update(extra)
        opts['format'] = format_string
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=False)
                if not info:
                    continue
                if info.get('url'):
                    return info['url']
                formats = info.get('formats') or []
                if not formats:
                    continue
                def score(f):
                    has_audio = f.get('acodec') and f.get('acodec') != 'none'
                    has_video = f.get('vcodec') and f.get('vcodec') != 'none'
                    if f.get('vcodec', '').lower().find('av01') != -1:
                        return (-1, 0, 0)
                    height = f.get('height') or 0
                    tbr = f.get('tbr') or 0
                    return (1 if (has_audio and has_video) else 0, height, tbr)
                formats_sorted = sorted(formats, key=score, reverse=True)
                for f in formats_sorted:
                    if 'url' in f:
                        proto = f.get('protocol') or ''
                        if any(p in proto for p in ('https', 'http', 'm3u8')) or proto == '':
                            return f['url']
        except Exception as e:
            logger.debug("get_stream_url attempt failed with extractor_args=%s: %s", extra.get('extractor_args'), e)
            continue
    return None

def download_youtube_video(url, output_path):
    logger.info("download_youtube_video start for %s -> %s", url, output_path)
    base_no_ext = output_path
    if base_no_ext.lower().endswith('.mp4'):
        base_no_ext = base_no_ext[:-4]

    extractor_strategies = [
        'player_client=android,web',
        'player_client=web',
        'player_client=android',
    ]

    extra_strategy_variants = extractor_strategies + ['player_client=android,web;skip=hls,dash']

    if yt_dlp is not None:
        format_string = 'bestvideo[ext=mp4][vcodec!*=av01]+bestaudio[ext=m4a]/best[ext=mp4][vcodec!*=av01]'
        
        for eargs in extra_strategy_variants:
            opts = COMMON_YDL_OPTS_BASE.copy()
            opts['outtmpl'] = base_no_ext + '.%(ext)s'
            opts['extractor_args'] = {'youtube': eargs}
            opts['format'] = format_string 
            try:
                logger.info("yt_dlp try extractor_args=%s, format=%s", eargs, format_string)
                with yt_dlp.YoutubeDL(opts) as ydl:
                    ydl.download([url])
            except Exception as e:
                logger.warning("download attempt failed with strategy: %s -> %s", {'extractor_args': eargs}, e)
                continue

            candidates = _find_downloaded_file(base_no_ext)
            if not candidates:
                logger.warning("yt_dlp produced no candidates for prefix %s", base_no_ext)
                continue

            candidates = sorted(candidates, key=lambda p: os.path.getsize(p) if os.path.exists(p) else 0, reverse=True)
            downloaded = candidates[0]
            logger.info("yt_dlp downloaded candidate %s", downloaded)

            ok = _remux_to_mp4_if_needed(downloaded, output_path)
            if ok and os.path.exists(output_path):
                logger.info("download_youtube_video success via yt_dlp -> %s", output_path)
                return True
            else:
                logger.warning("post-download processing failed for %s", downloaded)
        logger.error("All yt_dlp strategies failed for url: %s", url)

    if PytubeYouTube is not None:
        try:
            logger.info("Trying pytube fallback for %s", url)
            streams = PytubeYouTube(url).streams.filter(progressive=True, file_extension='mp4').order_by('resolution').desc()
            if streams:
                stream = streams.first()
                stream.download(output_path=os.path.dirname(output_path), filename=os.path.basename(output_path))
                if os.path.exists(output_path):
                    logger.info("download_youtube_video success via pytube -> %s", output_path)
                    return True
            streams = PytubeYouTube(url).streams.filter(adaptive=True, file_extension='mp4', video_codec='avc1').order_by('resolution').desc()
            if streams:
                s = streams.first()
                tmp = os.path.join(os.path.dirname(output_path), "pytube_tmp." + (s.subtype or "mp4"))
                s.download(output_path=os.path.dirname(output_path), filename=os.path.basename(tmp))
                ok = _remux_to_mp4_if_needed(tmp, output_path)
                if ok and os.path.exists(output_path):
                    logger.info("download_youtube_video success via pytube adaptive -> %s", output_path)
                    return True
        except Exception as e:
            logger.exception("pytube fallback failed: %s", e)

    logger.error("download_youtube_video failed for url: %s", url)
    return False
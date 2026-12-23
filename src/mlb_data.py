from pathlib import Path
from bs4 import BeautifulSoup
from curl_cffi import requests as cffi_requests
import pandas as pd
import statsapi
from tqdm.auto import tqdm


def extract_game_events(game_pk: int, game_date: str) -> list[dict]:
    """Extract pitches and 1B pitcher pickoffs with pre-event base state."""
    feed = statsapi.get("game", {"gamePk": game_pk})
    all_plays = feed.get("liveData", {}).get("plays", {}).get("allPlays", [])
    rows = []

    prev_half = None
    bases = {"1B": None, "2B": None, "3B": None}

    for play in all_plays:
        about = play.get("about", {})
        half_key = (about.get("inning"), about.get("halfInning"))
        if half_key != prev_half:
            bases = {"1B": None, "2B": None, "3B": None}
            prev_half = half_key

        matchup = play.get("matchup", {})
        pitcher = matchup.get("pitcher", {})
        pitch_hand = matchup.get("pitchHand", {}).get("code")

        runners_by_idx = {}
        for r in play.get("runners", []):
            pidx = r.get("details", {}).get("playIndex")
            if pidx is not None:
                runners_by_idx.setdefault(pidx, []).append(r)

        cur_bases = dict(bases)
        pre_balls, pre_strikes = 0, 0
        disengagements = 0

        for ev in play.get("playEvents", []):
            ev_idx = ev.get("index")
            ev_type = ev.get("type")
            details = ev.get("details", {})
            code = details.get("code", "")
            from_catcher = bool(details.get("fromCatcher", False))

            is_pitch = ev_type == "pitch"
            is_pickoff_1b = (ev_type == "pickoff") and (code == "1") and (not from_catcher)

            if (is_pitch or is_pickoff_1b) and (cur_bases["1B"] is not None):
                pitch_data = ev.get("pitchData", {})
                rows.append({
                    "game_date": game_date,
                    "game_pk": game_pk,
                    "at_bat_index": play.get("atBatIndex"),
                    "event_index": ev_idx,
                    "pitcher_id": pitcher.get("id"),
                    "pitcher_name": pitcher.get("fullName"),
                    "pitch_hand": pitch_hand,
                    "action": "pitch" if is_pitch else "pickoff_1b",
                    "description": details.get("description", ""),
                    "prior_disengagements": disengagements,
                    "on_1b": True,
                    "on_2b": cur_bases["2B"] is not None,
                    "on_3b": cur_bases["3B"] is not None,
                    "pre_balls": pre_balls,
                    "pre_strikes": pre_strikes,
                    "pitch_type": details.get("type", {}).get("code") if is_pitch else None,
                    "start_speed": pitch_data.get("startSpeed") if is_pitch else None,
                    "play_id": ev.get("playId"),
                })

            if details.get("disengagementNum") is not None:
                disengagements = max(disengagements, int(details["disengagementNum"]))
            elif ev_type == "stepoff" or is_pickoff_1b:
                disengagements += 1

            ev_count = ev.get("count", {})
            pre_balls = ev_count.get("balls", pre_balls)
            pre_strikes = ev_count.get("strikes", pre_strikes)

            if ev_idx in runners_by_idx:
                for r in runners_by_idx[ev_idx]:
                    start_b = r.get("movement", {}).get("start")
                    if start_b in cur_bases:
                        cur_bases[start_b] = None
                for r in runners_by_idx[ev_idx]:
                    mov = r.get("movement", {})
                    end_b = mov.get("end")
                    if (not mov.get("isOut")) and (end_b in cur_bases):
                        cur_bases[end_b] = r.get("details", {}).get("runner", {}).get("id")

        bases = {
            "1B": matchup.get("postOnFirst", {}).get("id"),
            "2B": matchup.get("postOnSecond", {}).get("id"),
            "3B": matchup.get("postOnThird", {}).get("id"),
        }

    return rows


def load_runner_on_1b_events(start_date: str, end_date: str, cache_path: Path) -> pd.DataFrame:
    """Load runner-on-1B pitches and 1B pitcher pickoffs, caching to Parquet."""
    if cache_path.exists():
        df = pd.read_parquet(cache_path)
        return df[(df["on_1b"]) & (df["action"].isin(["pitch", "pickoff_1b"]))].reset_index(drop=True)

    sched = statsapi.schedule(start_date=start_date, end_date=end_date)
    games = [g for g in sched if g.get("status") == "Final" and g.get("game_type") == "R"]
    rows = []
    for g in tqdm(games, desc="Fetching MLB games"):
        rows.extend(extract_game_events(g["game_id"], g["game_date"]))

    df = pd.DataFrame(rows)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    return df


def download_savant_clip(play_id: str, out_path: Path) -> Path:
    """Download a Baseball Savant broadcast MP4 clip by playId."""
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path

    page = cffi_requests.get(
        f"https://baseballsavant.mlb.com/sporty-videos?playId={play_id}",
        impersonate="chrome",
        timeout=20,
    )
    page.raise_for_status()
    src = BeautifulSoup(page.text, "lxml").find("source")
    if not (src and src.has_attr("src")):
        raise ValueError(f"No video source found for playId={play_id}")

    clip = cffi_requests.get(
        src["src"],
        impersonate="chrome",
        headers={"Referer": "https://baseballsavant.mlb.com/"},
        timeout=45,
    )
    clip.raise_for_status()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(clip.content)
    return out_path

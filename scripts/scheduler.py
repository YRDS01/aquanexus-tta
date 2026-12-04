"""Planificateur interne : lance update_all.py une fois par mois (le 5, quand les sources sont à jour).

Tourne en continu dans le conteneur « updater ». Au démarrage, lance une mise à jour si la dernière date de plus de 35 jours.
"""
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from clarity import db  # noqa: E402

PROJECT = os.environ.get("GEE_PROJECT", "clarity-tta")
DAY = int(os.environ.get("UPDATE_DAY", "5"))


def last_ok():
    log = db.read_table("update_log")
    if log is None or log[log["status"] == "OK"].empty:
        return None
    return datetime.strptime(log[log["status"] == "OK"].iloc[-1]["run_at"], "%Y-%m-%d %H:%M")


def due(now):
    last = last_ok()
    if last is None or (now - last).days > 35:
        return True
    return now.day >= DAY and (last.year, last.month) != (now.year, now.month)


def main():
    while True:
        now = datetime.now()
        if due(now):
            print(f"[{now:%Y-%m-%d %H:%M}] mise à jour…", flush=True)
            subprocess.run([sys.executable, str(ROOT / "scripts" / "update_all.py"), "--project", PROJECT], cwd=ROOT)
        time.sleep(6 * 3600)


if __name__ == "__main__":
    main()

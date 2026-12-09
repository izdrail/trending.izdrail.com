"""Alert rules, evaluation, de-duplication and notifications, ported from trafic services/alerts.ts.
Notification channels are env-configured (TRAFFIC_SLACK_WEBHOOK_URL, TRAFFIC_SMTP_HOST/PORT/USER/
PASS/FROM/ALERT_TO); when unconfigured, alerts stay pending and notify_pending is a no-op.
"""
from __future__ import annotations

import json
import logging
import os
import smtplib
import urllib.request
from datetime import datetime, timezone
from email.message import EmailMessage
from typing import Any, Dict, List, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.traffic.dates import add_days, today
from app.traffic.services.metrics import pct_change

log = logging.getLogger("traffic.alerts")


def list_rules(db: Session) -> List[Dict[str, Any]]:
    return [dict(r) for r in db.execute(text("SELECT * FROM tr_alert_rules ORDER BY created_at DESC")).mappings().all()]


def create_rule(db: Session, rule: Dict[str, Any]) -> int:
    r = db.execute(text("""INSERT INTO tr_alert_rules (name, website_id, metric, condition, threshold, window_days, severity, enabled, created_at)
        VALUES (:name, :wid, :metric, :cond, :thr, :win, :sev, :en, :now)"""),
        {"name": rule.get("name") or "Rule", "wid": rule.get("website_id"), "metric": rule.get("metric") or "clicks",
         "cond": rule.get("condition") or "pct_drop", "thr": rule.get("threshold", 20), "win": rule.get("window_days", 7),
         "sev": rule.get("severity") or "warning", "en": rule.get("enabled", 1), "now": datetime.now(timezone.utc)})
    db.commit()
    return r.lastrowid


def update_rule(db: Session, rule_id: int, patch: Dict[str, Any]) -> bool:
    fields = [f for f in ("name", "website_id", "metric", "condition", "threshold", "window_days", "severity", "enabled")
              if f in patch]
    if not fields:
        return False
    sets = ", ".join(f"{f} = :{f}" for f in fields)
    r = db.execute(text(f"UPDATE tr_alert_rules SET {sets} WHERE id = :id"), {**{f: patch[f] for f in fields}, "id": rule_id})
    db.commit()
    return r.rowcount > 0


def delete_rule(db: Session, rule_id: int) -> bool:
    r = db.execute(text("DELETE FROM tr_alert_rules WHERE id = :id"), {"id": rule_id})
    db.commit()
    return r.rowcount > 0


def _open_alert_exists(db: Session, fingerprint: str) -> bool:
    return db.execute(text("SELECT id FROM tr_alerts WHERE fingerprint = :fp AND status IN ('open','acknowledged')"),
                      {"fp": fingerprint}).first() is not None


def raise_alert(db: Session, rule_id: Optional[int], website_id: Optional[int], severity: str,
                title: str, detail: str, fingerprint: str) -> Optional[int]:
    """One open (or acknowledged-but-unresolved) alert per fingerprint."""
    if _open_alert_exists(db, fingerprint):
        return None
    r = db.execute(text("INSERT INTO tr_alerts (rule_id, website_id, severity, title, detail, fingerprint, status, created_at) "
                        "VALUES (:rid, :wid, :sev, :title, :detail, :fp, 'open', :now)"),
                   {"rid": rule_id, "wid": website_id, "sev": severity, "title": title, "detail": detail, "fp": fingerprint,
                    "now": datetime.now(timezone.utc)})
    db.commit()
    return r.lastrowid


def evaluate_rules(db: Session) -> int:
    """Evaluate all enabled rules against stored data."""
    rules = [dict(r) for r in db.execute(text("SELECT * FROM tr_alert_rules WHERE enabled = 1")).mappings().all()]
    raised = 0
    for rule in rules:
        if rule["website_id"]:
            sites = [{"id": rule["website_id"], "display_name": "", "domain": ""}]
        else:
            sites = [dict(r) for r in db.execute(text("SELECT id, display_name, domain FROM tr_websites WHERE active = 1")).mappings().all()]
        for s in sites:
            if _evaluate_rule_on_site(db, rule, s["id"], s["display_name"] or s["domain"]):
                raised += 1
    return raised


def _evaluate_rule_on_site(db: Session, rule: Dict[str, Any], website_id: int, site_name: str) -> bool:
    win, threshold = int(rule["window_days"]), float(rule["threshold"])
    end = add_days(today(), -1)
    frm = add_days(end, -(win - 1))
    prev_from, prev_to = add_days(frm, -win), add_days(frm, -1)
    fp = f"{rule['id']}:{website_id}:{rule['metric']}:{rule['condition']}"
    label = site_name or f"website {website_id}"

    if rule["condition"] == "stale_sync":
        row = db.execute(text("SELECT last_synced_at FROM tr_websites WHERE id = :wid"), {"wid": website_id}).mappings().first()
        last = row["last_synced_at"] if row else None
        stale = True
        if last:
            s = str(last)
            try:
                then = datetime.fromisoformat(s.replace("Z", "+00:00").replace(" ", "T"))
                if then.tzinfo is None:
                    then = then.replace(tzinfo=timezone.utc)
                stale = then.timestamp() < datetime.now(timezone.utc).timestamp() - threshold * 3600
            except ValueError:
                stale = True
        if not stale:
            return False
        return raise_alert(db, rule["id"], website_id, rule["severity"], f"{label}: sync stale",
                           f"No successful sync for over {threshold:.0f}h (last: {last or 'never'}).", fp) is not None

    tables = {"clicks": ("tr_daily_gsc_metrics", "clicks"), "impressions": ("tr_daily_gsc_metrics", "impressions"),
              "bing_clicks": ("tr_daily_bing_metrics", "clicks"), "bing_impressions": ("tr_daily_bing_metrics", "impressions")}
    tbl = tables.get(rule["metric"])
    if not tbl:
        return False

    def _sum(a: str, b: str):
        return db.execute(text(f"SELECT SUM({tbl[1]}) v FROM {tbl[0]} WHERE website_id = :wid AND date BETWEEN :a AND :b"),
                          {"wid": website_id, "a": a, "b": b}).mappings().one()["v"]

    cur, prev = _sum(frm, end), _sum(prev_from, prev_to)
    if cur is None or prev is None or prev == 0:
        return False
    pct = pct_change(cur, prev)
    if pct is None:
        return False
    hit = pct <= -threshold if rule["condition"] == "pct_drop" else pct >= threshold
    if not hit:
        return False
    dir_word = "dropped" if rule["condition"] == "pct_drop" else "rose"
    return raise_alert(db, rule["id"], website_id, rule["severity"],
                       f"{label}: {rule['metric']} {dir_word} {abs(pct):.1f}%",
                       f"{rule['metric']} {dir_word} from {round(prev)} ({prev_from}..{prev_to}) to {round(cur)} "
                       f"({frm}..{end}), threshold {threshold:.0f}%.", fp) is not None


# ---------- Notifications ----------

def _send_slack(subject: str, body: str) -> bool:
    url = os.getenv("TRAFFIC_SLACK_WEBHOOK_URL", "")
    if not url:
        return False
    try:
        req = urllib.request.Request(url, data=json.dumps({"text": f"*{subject}*\n{body}"}).encode(),
                                     headers={"content-type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=15) as res:
            return 200 <= res.status < 300
    except Exception as e:
        log.warning("slack notify failed: %s", e)
        return False


def _send_email(subject: str, body: str) -> bool:
    host, to = os.getenv("TRAFFIC_SMTP_HOST", ""), os.getenv("TRAFFIC_ALERT_TO", "")
    if not host or not to:
        return False
    try:
        msg = EmailMessage()
        msg["From"] = os.getenv("TRAFFIC_SMTP_FROM", "traffic@localhost")
        msg["To"] = to
        msg["Subject"] = subject
        msg.set_content(body)
        port = int(os.getenv("TRAFFIC_SMTP_PORT", "25"))
        user, pw = os.getenv("TRAFFIC_SMTP_USER", ""), os.getenv("TRAFFIC_SMTP_PASS", "")
        cls = smtplib.SMTP_SSL if port == 465 else smtplib.SMTP
        with cls(host, port, timeout=15) as s:
            if user:
                s.login(user, pw)
            s.send_message(msg)
        return True
    except Exception as e:
        log.warning("email notify failed: %s", e)
        return False


def notify_pending(db: Session) -> int:
    pending = [dict(r) for r in db.execute(text("""SELECT a.*, w.domain FROM tr_alerts a
        LEFT JOIN tr_websites w ON w.id = a.website_id
        WHERE a.notified_at IS NULL AND a.status = 'open'""")).mappings().all()]
    if not pending:
        return 0
    sent = 0
    app_url = os.getenv("TRAFFIC_APP_URL", "")
    for a in pending:
        subject = f"[Trafic {str(a['severity']).upper()}] {a['title']}"
        body = f"{a['title']}\n\n{a['detail'] or ''}\n\nSite: {a['domain'] or 'all'}\nRaised: {a['created_at']}\n{app_url}/alerts"
        ok = _send_slack(subject, body) or _send_email(subject, body)
        if ok:
            db.execute(text("UPDATE tr_alerts SET notified_at = :now WHERE id = :id"),
                       {"now": datetime.now(timezone.utc), "id": a["id"]})
            sent += 1
    db.commit()
    return sent


def list_alerts(db: Session, status: Optional[str], limit: int, offset: int) -> Dict[str, Any]:
    clause = " WHERE a.status = :st" if status else ""
    params = {"st": status} if status else {}
    total = db.execute(text(f"SELECT COUNT(*) n FROM tr_alerts a{clause}"), params).scalar()
    rows = [dict(r) for r in db.execute(text(f"""SELECT a.*, w.domain website_domain, w.display_name website_name, r.name rule_name
        FROM tr_alerts a LEFT JOIN tr_websites w ON w.id = a.website_id LEFT JOIN tr_alert_rules r ON r.id = a.rule_id
        {clause} ORDER BY a.created_at DESC LIMIT :lim OFFSET :off"""),
        {**params, "lim": limit, "off": offset}).mappings().all()]
    return {"rows": rows, "total": total}


def set_alert_status(db: Session, alert_id: int, status: str) -> bool:
    col = "acknowledged_at" if status == "acknowledged" else "resolved_at"
    r = db.execute(text(f"UPDATE tr_alerts SET status = :st, {col} = :now WHERE id = :id"),
                   {"st": status, "now": datetime.now(timezone.utc), "id": alert_id})
    db.commit()
    return r.rowcount > 0

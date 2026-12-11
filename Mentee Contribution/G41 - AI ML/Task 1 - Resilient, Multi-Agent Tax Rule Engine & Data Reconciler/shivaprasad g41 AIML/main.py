"""Command-line entry point.   python main.py --help"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

from app_factory import build_system
from config import Settings


def cmd_run(a, sysm):
    if a.simulate_cloud_outage:
        sysm.router.set_cloud_outage_simulation(True)
        print("** Cloud outage simulation is ON: all AI tasks must use the local model **")
    defaults = {"client_id": a.client, "tax_jurisdiction": a.jurisdiction, "currency": a.currency}
    sub = sysm.supervisor.submit_paths([Path(f) for f in a.files], a.fy, defaults)
    if sub["duplicate"]:
        print(f"Identical input was already submitted as {sub['job_id']} (status {sub['status']}). Not processing again.")
        return
    for f, p in sub["rejected"]:
        print(f"  rejected file {f}: {p}")
    print(f"Job {sub['job_id']} received. Processing...")
    status = sysm.supervisor.run_job(sub["job_id"])
    print_job(sysm, sub["job_id"], status)


def print_job(sysm, jid, status):
    job = sysm.db.get_job(jid)
    n = sysm.db.one("SELECT COUNT(*) n FROM calculations WHERE job_id=?", [jid])["n"]
    r = sysm.db.one("SELECT COUNT(*) n FROM review_items WHERE job_id=? AND status='OPEN'", [jid])["n"]
    print(f"Status: {status}   calculated: {n}   open review items: {r}")
    if job["error"]:
        print("Error:", job["error"])
    out = Path(sysm.settings.output_dir) / jid
    if out.exists():
        print("Outputs:", out)
        for p in sorted(out.iterdir()):
            print("   ", p.name)
    for it in sysm.supervisor.list_review_items(jid):
        print(f"  REVIEW {it['review_id']} [{it['stage']}] {it['item'].issues}  suggested={it['item'].suggested}")


def main():
    for stream in (sys.stdout, sys.stderr):      # Windows consoles: avoid UnicodeEncodeError on symbols like the rupee sign
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Resilient Multi-Agent Tax Rule Engine & Data Reconciler")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="process files")
    r.add_argument("files", nargs="+")
    r.add_argument("--fy", default=f"{date.today().year}-{str(date.today().year + 1)[2:]}", help="financial year, e.g. 2026-27")
    r.add_argument("--client"); r.add_argument("--jurisdiction"); r.add_argument("--currency")
    r.add_argument("--simulate-cloud-outage", action="store_true")
    sub.add_parser("health", help="AI provider health check")
    sub.add_parser("resume", help="resume interrupted/failed jobs")
    sub.add_parser("reviews", help="list open human-review items")
    rv = sub.add_parser("review", help="resolve one review item")
    rv.add_argument("job_id"); rv.add_argument("review_id"); rv.add_argument("decision", choices=["APPROVE", "REJECT"])
    rv.add_argument("--approver", required=True); rv.add_argument("--set", nargs="*", default=[], metavar="field=value")
    rv.add_argument("--comment", default="")
    ru = sub.add_parser("rules", help="list rules"); ru.add_argument("--jurisdiction")
    ap_ = sub.add_parser("approve-rule", help="human approval of a rule version")
    ap_.add_argument("rule_id"); ap_.add_argument("version", type=int); ap_.add_argument("--approver", required=True); ap_.add_argument("--comment", default="")
    sub.add_parser("serve-api", help="start the FastAPI server")
    a = ap.parse_args()

    if a.cmd == "serve-api":
        import uvicorn
        uvicorn.run("api:app", host="127.0.0.1", port=8000)
        return
    sysm = build_system(Settings.from_env())
    if a.cmd == "run":
        cmd_run(a, sysm)
    elif a.cmd == "health":
        for k, h in sysm.router.health().items():
            print(f"{k:6} model={h.model:14} available={h.available!s:5} {h.detail}")
    elif a.cmd == "resume":
        for jid, st in sysm.supervisor.resume_interrupted():
            print(jid, st)
    elif a.cmd == "reviews":
        for it in sysm.supervisor.list_review_items():
            print(it["job_id"], it["review_id"], it["stage"], it["item"].issues)
    elif a.cmd == "review":
        corr = dict(kv.split("=", 1) for kv in a.set)
        print(json.dumps(sysm.supervisor.resolve_review(a.job_id, a.review_id, a.decision, a.approver, corr, a.comment), indent=2, default=str))
    elif a.cmd == "rules":
        for ru in sysm.repo.all_rules(a.jurisdiction):
            print(f"{ru.rule_id:28} v{ru.rule_version} {ru.jurisdiction} {ru.asset_category:10} {ru.calculation_method:9} {ru.depreciation_rate}% "
                  f"{ru.effective_start}..{ru.effective_end or 'open'} [{ru.verification_status}]")
    elif a.cmd == "approve-rule":
        ru = sysm.repo.approve(a.rule_id, a.version, a.approver, a.comment)
        print(f"{ru.rule_id} v{ru.rule_version} -> {ru.verification_status}")


if __name__ == "__main__":
    sys.exit(main())

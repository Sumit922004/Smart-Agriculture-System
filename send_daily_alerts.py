"""
Sends each opted-in farmer today's weather action alerts by SMS or WhatsApp.

Only farmers who chose SMS/WhatsApp, saved a phone number AND a farm location are
messaged, and only when there is something to act on (an all-clear is not sent).
Needs Twilio credentials and OPENWEATHER_API_KEY in .env.

Run once a day from a scheduler, e.g. at 6 AM:
  Linux cron:      0 6 * * * cd /path/to/app && python send_daily_alerts.py
  Windows:         Task Scheduler -> python send_daily_alerts.py (start in the app folder)
Use --dry-run to print the messages without sending them.
"""
import sys

import db_manager
from ml_models.notification_service import send_alert_notification
from ml_models.outbreak_alerts import user_farm_alerts
from ml_models.weather_alerts import as_dashboard_alerts

ACTIONABLE = {'danger', 'warning', 'info'}


def main(dry_run=False):
    users = db_manager.users_with_phone_alerts()
    sent = skipped = failed = 0
    for u in users:
        lang = u.get('language') or 'en'
        result = user_farm_alerts(u, lang)
        if 'error' in result:
            print(f"{u['username']}: forecast unavailable ({result['error']})")
            failed += 1
            continue
        alerts = [a for a in as_dashboard_alerts(result) if a['type'] in ACTIONABLE]
        if not alerts:
            skipped += 1
            continue
        if dry_run:
            print(f"--- {u['username']} ({u['alert_channel']}, {u['farm_name']}, {lang}):")
            for a in alerts:
                print(f"  {a['category']}: {a['message']}")
            sent += 1
            continue
        res = send_alert_notification(u['phone_number'], u['alert_channel'], alerts)
        if 'error' in res:
            print(f"{u['username']}: {res['error']}")
            failed += 1
        else:
            sent += 1
    print(f"{'Would send' if dry_run else 'Sent'}: {sent}, nothing to report: {skipped}, failed: {failed} "
          f"(of {len(users)} opted-in farmers)")


if __name__ == '__main__':
    main(dry_run='--dry-run' in sys.argv)

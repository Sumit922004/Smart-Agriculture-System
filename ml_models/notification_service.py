import requests
from requests.auth import HTTPBasicAuth
from config import Config

TWILIO_MESSAGES_URL = 'https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json'


def format_alert_message(alerts):
    """Build a plain-text message body from the dashboard's smart-alerts list."""
    if not alerts:
        return "AgriSmart AI: All environmental and soil parameters look stable right now. No active alerts."

    lines = ["AgriSmart AI:"]
    for alert in alerts:
        lines.append(f"- {alert.get('category', '')} — {alert.get('message', '')}")
    return "\n".join(lines)


def send_alert_notification(phone_number, channel, alerts):
    """
    Send the current smart-alerts list to a farmer's phone via Twilio SMS or
    WhatsApp. Requires TWILIO_ACCOUNT_SID / TWILIO_AUTH_TOKEN / a sender
    number to be configured -- returns {'error': <message>} for any failure
    (missing credentials, no phone on file, network issue) so the caller can
    show a clear message instead of crashing.
    """
    if channel not in ('sms', 'whatsapp'):
        return {'error': 'No notification channel selected. Set your preference on the Notification Settings page.'}
    if not phone_number:
        return {'error': 'No phone number on file. Add one on the Notification Settings page.'}

    account_sid = Config.TWILIO_ACCOUNT_SID
    auth_token = Config.TWILIO_AUTH_TOKEN
    if not account_sid or not auth_token:
        return {'error': 'SMS/WhatsApp alerts need Twilio credentials configured on the server (TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, and a sender number).'}

    if channel == 'whatsapp':
        from_number = Config.TWILIO_WHATSAPP_FROM
        if not from_number:
            return {'error': 'WhatsApp alerts need TWILIO_WHATSAPP_FROM configured on the server.'}
        to_number = f'whatsapp:{phone_number}'
        from_number = f'whatsapp:{from_number}' if not from_number.startswith('whatsapp:') else from_number
    else:
        from_number = Config.TWILIO_SMS_FROM
        if not from_number:
            return {'error': 'SMS alerts need TWILIO_SMS_FROM configured on the server.'}
        to_number = phone_number

    message_body = format_alert_message(alerts)
    url = TWILIO_MESSAGES_URL.format(sid=account_sid)

    try:
        response = requests.post(
            url,
            data={'From': from_number, 'To': to_number, 'Body': message_body},
            auth=HTTPBasicAuth(account_sid, auth_token),
            timeout=10
        )
        if response.status_code not in (200, 201):
            print(f"Twilio API error {response.status_code}: {response.text}")
            return {'error': f'Twilio could not send the message (status {response.status_code}). Check the phone number and server credentials.'}
        return {'success': True, 'channel': channel}
    except requests.exceptions.RequestException as e:
        print(f"Twilio request failed: {e}")
        return {'error': 'Network error while sending the notification.'}

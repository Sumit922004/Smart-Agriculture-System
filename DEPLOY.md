# Deploying AgriSmart AI

This app needs at least **2 GB RAM** (PyTorch + XGBoost are heavy) and a disk
that survives restarts (SQLite database + uploaded leaf photos). A small VPS
is the best fit; see the note on platforms-as-a-service at the bottom if you'd
rather not manage a server yourself.

## 1. Before you deploy anywhere

- [ ] Set a real `SECRET_KEY` (see `.env.example` for how to generate one).
- [ ] Leave `FLASK_DEBUG` unset or `0`.
- [ ] Never run `python app.py` on the public server — that uses Flask's
      built-in dev server, which isn't built to handle real traffic or
      concurrent requests safely. Use gunicorn/waitress (below) instead.
- [ ] Fill in whichever of `GEMINI_API_KEY`, `DATA_GOV_API_KEY`,
      `OPENWEATHER_API_KEY`, `TWILIO_*` you want live — every one of them is
      optional and the app falls back gracefully without it.

## 2. Get a server and the code onto it

Any Ubuntu 22.04+ VPS works (DigitalOcean, Hetzner, Linode, AWS Lightsail —
roughly $6–12/month for 2GB RAM).

```bash
ssh youruser@your-server-ip
sudo apt update && sudo apt install -y python3-pip python3-venv git
git clone https://github.com/Sumit922004/Smart-Agriculture-System.git agri-app
cd agri-app
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 3. Configure environment variables

```bash
cp .env.example .env.production
nano .env.production   # fill in SECRET_KEY at minimum
```

Load it before running the app (or put these lines in your systemd service
file's `Environment=` directives instead — same idea):

```bash
set -a; source .env.production; set +a
```

## 4. Run it with a real WSGI server

```bash
gunicorn -w 2 -b 127.0.0.1:8000 app:app
```

`-w 2` runs 2 worker processes — a reasonable starting point for a small VPS.
Keep it running with a process manager so it restarts on crash or reboot; the
simplest is systemd:

```ini
# /etc/systemd/system/agrismart.service
[Unit]
Description=AgriSmart AI
After=network.target

[Service]
User=youruser
WorkingDirectory=/home/youruser/agri-app
EnvironmentFile=/home/youruser/agri-app/.env.production
ExecStart=/home/youruser/agri-app/venv/bin/gunicorn -w 2 -b 127.0.0.1:8000 app:app
Restart=always

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable --now agrismart
```

## 5. Put Nginx + HTTPS in front of it

```bash
sudo apt install -y nginx certbot python3-certbot-nginx
```

```nginx
# /etc/nginx/sites-available/agrismart
server {
    listen 80;
    server_name yourdomain.com;

    client_max_body_size 20M;  # leaf photo uploads

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```

```bash
sudo ln -s /etc/nginx/sites-available/agrismart /etc/nginx/sites-enabled/
sudo nginx -t && sudo systemctl reload nginx
sudo certbot --nginx -d yourdomain.com   # free HTTPS certificate, auto-renews
```

Once HTTPS is live, add `SESSION_COOKIE_SECURE=1` to `.env.production` and
restart the service — without it, login cookies would still work over HTTP,
which you no longer want once a real certificate is in place.

## 6. Point your domain at the server

Add an `A` record for `yourdomain.com` pointing at the server's IP address.
DNS changes can take a few minutes to a few hours to propagate.

## 7. Back up the database

`agri_system.db` is a single SQLite file — back it up regularly:

```bash
crontab -e
# add:
0 3 * * * cp /home/youruser/agri-app/agri_system.db /home/youruser/backups/agri_system_$(date +\%F).db
```

## Testing production mode locally first (Windows)

Before touching a real server, you can sanity-check that gunicorn-style
serving works at all by running the Windows equivalent (waitress) on your own
machine:

```powershell
$env:SECRET_KEY = "some-long-random-string-for-testing"
waitress-serve --port=8000 app:app
```

Then open http://localhost:8000 — this is the same code path a real
deployment uses (`app.run(debug=True)` is skipped entirely), so it's a good
way to catch anything that only breaks outside debug mode.

## Alternative: Render / Railway / Fly.io

These are easier to set up than a VPS but need a **persistent volume**
attached, or you'll lose the database and uploaded photos on every deploy.
The included `Procfile` (`web: gunicorn -w 2 -b 0.0.0.0:$PORT app:app`) is
ready for any of them — set the same environment variables from
`.env.example` in their dashboard, and mount a volume at the project root
(or repoint `DATABASE_PATH` / `UPLOAD_FOLDER` at the mounted path).

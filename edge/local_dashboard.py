"""Local event dashboard. Start with python -m edge.local_dashboard."""

import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

EVENTS = Path(__file__).resolve().parent.parent / "events"
PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Edge AI Events</title>
<style>
body{font:16px system-ui;background:#101827;color:#e5e7eb;margin:2rem}
header{display:flex;align-items:center;justify-content:space-between}
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:1rem}
article{background:#1f2937;border-radius:12px;padding:1rem}
img{width:100%;height:160px;object-fit:contain;background:#111827;border-radius:8px}
small{color:#aab7cb} h2{font-size:1.1rem;margin:.6rem 0}
</style></head><body>
<header><h1>Edge AI events</h1><small id="status">Loading</small></header>
<p id="counts"></p><main id="cards"></main>
<script>
async function refresh(){
  try{
    const response=await fetch('/events',{cache:'no-store'});
    if(!response.ok) throw new Error();
    const events=await response.json();
    const cards=document.getElementById('cards');
    cards.replaceChildren();
    const targets=events.filter(e=>e.label==='target').length;
    document.getElementById('counts').textContent=
      'Recent events: '+events.length+' | Target: '+targets+' | Electronics: '+(events.length-targets);
    for(const e of events){
      const card=document.createElement('article');
      const img=document.createElement('img');
      img.src='/image/'+e.id; img.alt=e.label;
      const title=document.createElement('h2'); title.textContent=e.label;
      const detail=document.createElement('small');
      detail.textContent=new Date(e.timestamp).toLocaleString()+' · score '+Number(e.confidence).toFixed(2);
      card.append(img,title,detail); cards.append(card);
    }
    document.getElementById('status').textContent='Updated '+new Date().toLocaleTimeString();
  }catch(e){document.getElementById('status').textContent='Refresh failed';}
}
refresh(); setInterval(refresh,3000);
</script></body></html>"""


def recent_events(label=None, start_date=None, end_date=None):
    records = []
    for path in EVENTS.glob("*.json"):
        if not re.fullmatch(r"[0-9a-f]{32}", path.stem):
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("id") == path.stem:
                event_date = record.get("timestamp", "")[:10]
                if label and record.get("label") != label:
                    continue
                if start_date and event_date < start_date:
                    continue
                if end_date and event_date > end_date:
                    continue
                records.append(record)
        except (OSError, ValueError):
            continue
    return sorted(records, key=lambda item: item["timestamp"], reverse=True)[:100]


class Handler(BaseHTTPRequestHandler):
    def respond(self, data, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            self.respond(PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/events":
            self.respond(json.dumps(recent_events()).encode(), "application/json")
        elif re.fullmatch(r"/image/[0-9a-f]{32}", path):
            image = EVENTS / (path.rsplit("/", 1)[1] + ".jpg")
            try:
                self.respond(image.read_bytes(), "image/jpeg")
            except FileNotFoundError:
                self.send_error(404)
        else:
            self.send_error(404)

    def log_message(self, format, *args):
        pass


if __name__ == "__main__":
    print("Dashboard: http://127.0.0.1:8765")
    ThreadingHTTPServer(("127.0.0.1", 8765), Handler).serve_forever()

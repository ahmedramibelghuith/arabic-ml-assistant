"""Local-only development API; do not expose this stdlib server publicly."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from .rag import answer_question


def serve(retriever, model, base_url, extractive, port):
    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,payload):
            content=json.dumps(payload,ensure_ascii=False).encode()
            self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Content-Length',str(len(content)));self.end_headers();self.wfile.write(content)

        def do_GET(self):
            if self.path=='/health':self.reply(200,dict(status='ok',passages=len(retriever.documents)))
            else:self.reply(404,dict(error='Not found'))

        def do_POST(self):
            if self.path!='/ask':self.reply(404,dict(error='Not found'));return
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=16384:raise ValueError('Request must contain 1–16384 bytes')
                if self.headers.get('Content-Type','').split(';')[0]!='application/json':raise ValueError('Content-Type must be application/json')
                payload=json.loads(self.rfile.read(size))
                if not isinstance(payload,dict):raise ValueError('Expected JSON object')
                self.reply(200,answer_question(payload.get('question'),retriever,model,base_url,extractive))
            except (ValueError,UnicodeDecodeError) as exc:self.reply(400,dict(error=str(exc)))
            except RuntimeError as exc:self.reply(502,dict(error=str(exc)))

        def setup(self):
            super().setup();self.connection.settimeout(200)
    print(f'Local API: http://127.0.0.1:{port}')
    with ThreadingHTTPServer(('127.0.0.1',port),Handler) as server:
        try:server.serve_forever()
        except KeyboardInterrupt:pass

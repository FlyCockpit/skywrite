# TEST ONLY. Owned-loopback stand-in for an OpenAI-compatible provider
# (llama-server, Ollama, LM Studio, whisper.cpp). Prints its port, appends one
# JSON line per request to argv[1], and exits after 120 idle seconds.
import json, os, selectors, sys, threading
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer

LOG = sys.argv[1]


class Server(ThreadingHTTPServer):
    # Join every in-flight handler thread in server_close() so shutdown
    # triggered by `last-answer` never exits before its response is flushed.
    daemon_threads = False
    def __init__(self, server_address, handler_class):
        super().__init__(server_address, handler_class)
        self._wake_r, self._wake_w = os.pipe()
        os.set_blocking(self._wake_r, False)
        os.set_blocking(self._wake_w, False)
        self._stop_requested = threading.Event()
        self._listener_closed = threading.Event()
        self._stop_lock = threading.Lock()

    def stop_listening(self):
        """Close the listening socket synchronously before returning."""
        with self._stop_lock:
            if not self._stop_requested.is_set():
                self._stop_requested.set()
                if self._wake_w is not None:
                    try:
                        os.write(self._wake_w, b'x')
                    except OSError:
                        pass
        self._listener_closed.wait()

    def serve_until_idle(self, idle_timeout=120):
        sel = selectors.DefaultSelector()
        sel.register(self.socket, selectors.EVENT_READ, data='accept')
        sel.register(self._wake_r, selectors.EVENT_READ, data='wake')
        try:
            while not self._stop_requested.is_set():
                events = sel.select(timeout=idle_timeout)
                if not events or self._stop_requested.is_set():
                    break
                for key, _ in events:
                    if key.data == 'accept' and not self._stop_requested.is_set():
                        self._handle_request_noblock()
        finally:
            for fd in (self.socket, self._wake_r):
                try:
                    sel.unregister(fd)
                except (KeyError, ValueError):
                    pass
            sel.close()
            # Close only the listening socket before waking stop_listening()
            # callers so any subsequent client connect() gets ECONNREFUSED
            # before the final response is written, then join active handlers.
            HTTPServer.server_close(self)
            self._listener_closed.set()
            with self._stop_lock:
                wake_w = self._wake_w
                self._wake_w = None
            for fd in (self._wake_r, wake_w):
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            super().server_close()


def multipart(content_type, body):
    boundary = content_type.split('boundary=', 1)[1].encode()
    fields, files = {}, {}
    for part in body.split(b'--' + boundary)[1:]:
        if part.startswith(b'--'):
            break
        head, _, value = part[2:].partition(b'\r\n\r\n')
        value = value[:-2]
        disposition = head.split(b'\r\n')[0].decode()
        name = disposition.split('name="', 1)[1].split('"', 1)[0]
        if 'filename="' in disposition:
            files[name] = {'filename': disposition.split('filename="', 1)[1].split('"', 1)[0],
                           'bytes': len(value), 'riff': value[:4] == b'RIFF'}
        else:
            fields.setdefault(name, []).append(value.decode())
    return fields, files


class Handler(BaseHTTPRequestHandler):
    # Bound every accepted socket so no stalled client can hang server_close().
    timeout = 30
    half_bad = 0
    focus_calls = {}
    state_lock = threading.Lock()
    log_lock = threading.Lock()

    def log_message(self, *args):
        pass

    def reply(self, status, value):
        data = json.dumps(value).encode()
        self.close_connection = True
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Connection', 'close')
        self.end_headers()
        self.wfile.write(data)
        self.wfile.flush()

    def record(self, entry):
        entry['headers'] = {k.lower(): v for k, v in self.headers.items()}
        entry['method'] = self.command
        entry['path'] = self.path
        with Handler.log_lock:
            with open(LOG, 'a') as log:
                log.write(json.dumps(entry) + '\n')

    def do_GET(self):
        self.record({})
        if self.path == '/v1/models':
            self.reply(200, {'object': 'list', 'data': [
                {'id': 'vision-small', 'object': 'model', 'owned_by': 'llamacpp'},
                {'id': 'vlm', 'architecture': {'input_modalities': ['text', 'image'], 'output_modalities': ['text']}},
                {'id': 'text-only', 'architecture': {'input_modalities': ['text'], 'output_modalities': ['text']}},
                {'id': 'vlm-structured', 'supported_parameters': ['response_format', 'structured_outputs'],
                 'architecture': {'input_modalities': ['text', 'image', 'video'], 'output_modalities': ['text']}},
            ]})
        else:
            self.reply(404, {'error': {'message': 'not found'}})

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get('Content-Length', '0')))
        content_type = self.headers.get('Content-Type', '')
        if self.path == '/v1/audio/transcriptions':
            fields, files = multipart(content_type, body)
            self.record({'fields': fields, 'files': files, 'content_type': content_type})
            model = fields.get('model', [''])[0]
            if model == 'text-only-asr':
                self.reply(200, {'text': 'hello there'})
                return
            self.reply(200, {'text': 'hello there', 'words': [
                {'word': 'hello', 'start': 0.2, 'end': 0.5},
                {'word': 'there', 'start': 0.6, 'end': 0.9}]})
            return
        request = json.loads(body)
        self.record({'body': request})
        model = request.get('model')
        images = [part for message in request.get('messages', [])
                  for part in (message.get('content') if isinstance(message.get('content'), list) else [])
                  if part.get('type') == 'image_url']
        if model == 'slow':
            # Hold the connection silent until the client times out and closes
            # it (bounded by Handler.timeout), avoiding any fixed sleep race.
            self.close_connection = True
            try:
                while self.rfile.read(1):
                    pass
            except OSError:
                pass
            return
        if model == 'text-only' and images:
            self.reply(500, {'error': {'code': 500, 'type': 'server_error',
                                       'message': 'image input is not supported - hint: if this is unexpected, you may need to provide the mmproj'}})
            return
        content = '<think>\nchecking the frame\n</think>\n{"summary": "a test frame", "people_count": 0}'
        if model == 'plain-500' and 'FOCUS TASK' not in json.dumps(request.get('messages', [])):
            self.reply(500, {'error': {'code': 500, 'message': 'description backend failed'}})
            return
        messages = request.get('messages', [])
        first = messages[0].get('content') if messages else ''
        prompt = first[0].get('text', '') if isinstance(first, list) else str(first)
        if 'FOCUS TASK' in prompt:
            # Focus answers: good boxes, or (by model name) wrong ones first.
            if 'Find the bounding box of every visible human face.' in prompt:
                good = {'faces': [{'box': [0.1, 0.2, 0.4, 0.8]}]}
            else:
                good = {'faces': [{'box': [0.1, 0.2, 0.4, 0.8], 'position': 'left'}]}
            bad = {'faces': [{'box': [0.6, 0.2, 0.3, 0.8], 'position': 'left'}]}
            retry = len(messages) > 1
            with Handler.state_lock:
                calls = Handler.focus_calls[model] = Handler.focus_calls.get(model, 0) + 1
            answer = good
            if model == 'focus-bad' and not retry:
                answer = {'faces': [{'box': [-0.01, 0.2, 0.4, 1.01], 'position': 'left', 'extra': 1}]}
            if model == 'focus-never':
                answer = bad
            if model == 'focus-half' and calls <= 2:
                answer = bad
            two_parts = 'This request has two parts' in prompt and not retry
            if model == 'combined-500' and two_parts and calls == 1:
                self.reply(500, {'error': {'code': 500, 'message': 'combined backend failed'}})
                return
            if model == 'focus-500' and not two_parts and calls == 1:
                self.reply(500, {'error': {'code': 500, 'message': 'focus backend failed'}})
                return
            if two_parts:
                value = {'description': {'summary': 'a test frame', 'people_count': 0}, 'focus': answer}
            else:
                value = {'focus': answer}
            content = json.dumps(value)
            if model == 'combined-garbage' and two_parts:
                content = 'not json at all'
        usage = {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}
        if model == 'last-answer':
            usage['cost'] = 0.25
        if model == 'half-bad':
            # The first answer is not JSON; both completed requests report a cost.
            with Handler.state_lock:
                Handler.half_bad += 1
                first = Handler.half_bad == 1
            usage['cost'] = 0.25
            if first:
                content = 'not json at all'
        if model == 'last-answer':
            # Close the listener before replying so later connections are
            # guaranteed to be refused once the client receives this answer.
            self.server.stop_listening()
        self.reply(200, {'object': 'chat.completion', 'model': model,
                         'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': content}}],
                         'usage': usage})


server = Server(('127.0.0.1', 0), Handler)
print(server.server_address[1], flush=True)
server.serve_until_idle(120)

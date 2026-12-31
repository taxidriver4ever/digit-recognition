from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json, random, argparse
import numpy as np
from model import train
MODELS,X,Y,METRICS=train()
HTML=Path(__file__).parent/'static'/'index.html'
class Handler(BaseHTTPRequestHandler):
    def send_data(self,data,status=200,kind='application/json'):
        if not isinstance(data,bytes): data=json.dumps(data,ensure_ascii=False).encode()
        self.send_response(status); self.send_header('Content-Type',kind+'; charset=utf-8'); self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        if self.path=='/': self.send_data(HTML.read_bytes(),kind='text/html')
        elif self.path=='/api/metrics': self.send_data(METRICS)
        elif self.path=='/api/sample':
            i=random.randrange(len(X));self.send_data({'pixels':X[i].tolist(),'label':int(Y[i])})
        else:self.send_data({'error':'Not found'},404)
    def do_POST(self):
        if self.path!='/api/predict':return self.send_data({'error':'Not found'},404)
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=16000:raise ValueError('Invalid request length')
            obj=json.loads(self.rfile.read(size));p=np.asarray(obj['pixels'],dtype=float)
            if p.shape!=(64,) or not np.isfinite(p).all() or (p<0).any() or (p>16).any() or not p.any():raise ValueError('请输入非空的64个0–16像素值')
            m=MODELS['RBF-SVM'];row=p.reshape(1,-1);prediction=int(m.predict(row)[0]);probs=m.predict_proba(row)[0]
            self.send_data({'prediction':prediction,'probabilities':{int(k):float(v) for k,v in zip(m.classes_,probs)}})
        except (ValueError,KeyError,TypeError,OverflowError) as e:self.send_data({'error':str(e)},400)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8000);args=parser.parse_args()
    print(f'Open http://127.0.0.1:{args.port}',flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()

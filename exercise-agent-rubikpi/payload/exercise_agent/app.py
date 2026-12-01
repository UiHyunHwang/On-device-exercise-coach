import argparse,base64,logging,os,time
import requests
from pathlib import Path
from urllib.parse import urlparse
from flask import Flask,jsonify,request,send_from_directory,Response
from .engine import Engine
from .streaming import frames
from .avatar import AvatarManager
from .stereo_calibration import StereoCalibration
from .ground import FloorCalibration
from .stereo_test import StereoTest
from .assistant_tools import Documents

def create_app(root,engine=None):
    root=Path(root);app=Flask(__name__,static_folder=str(root/'web'),static_url_path='/static')
    app.config['MAX_CONTENT_LENGTH']=2_800_000;engine=engine or Engine(root);app.extensions['engine']=engine
    documents=Documents(root)
    avatar=AvatarManager(root,engine);app.extensions['avatar']=avatar
    calibration=StereoCalibration(root);app.extensions['stereo_calibration']=calibration
    ground=FloorCalibration(root,engine.stereo);app.extensions['floor_calibration']=ground
    diagnostic=StereoTest(root,engine);app.extensions['stereo_test']=diagnostic
    engine.camera_work_pending=lambda: (diagnostic.status()['phase'] in ('countdown','recording') or
        ground.status()['phase']=='capturing' or calibration.status()['phase']=='capturing')
    @app.before_request
    def local_origin():
        if request.method=='POST':
            origin=request.headers.get('Origin')
            if origin and urlparse(origin).netloc!=request.host:return jsonify(error='다른 사이트에서 온 요청입니다.'),403
            if not request.is_json:return jsonify(error='JSON 요청이 필요합니다.'),415
            if request.path!='/api/assistant/documents' and (request.content_length or 0)>8192:
                return jsonify(error='요청이 너무 큽니다.'),413
    @app.before_request
    def camera_demand():
        stereo=request.path.startswith('/api/stereo')
        preview=stereo and (request.path.endswith(('.jpg','.mjpg')) or request.path=='/api/stereo/status')
        if preview or request.path=='/stereo' or request.path=='/api/avatar/capture' or (stereo and request.method=='POST'):
            engine.request_camera_preview()

    @app.after_request
    def headers(response):
        response.headers['Cache-Control']='no-store';response.headers['X-Content-Type-Options']='nosniff'
        response.headers['Content-Security-Policy']="default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'"
        return response
    @app.get('/')
    def index():return send_from_directory(root/'web','index.html')
    @app.get('/stereo')
    def stereo():return send_from_directory(root/'web','stereo.html')
    @app.get('/api/stereo/test')
    def test_status():return jsonify(diagnostic.status())
    @app.post('/api/stereo/test')
    def test_command():
        payload=request.get_json(silent=True)
        if diagnostic.busy() and request.path!='/api/stereo/test':return jsonify(error='진단 테스트가 끝난 뒤 진행해 주세요.'),409
        if not isinstance(payload,dict):return jsonify(error='JSON 객체가 필요합니다.'),400
        if payload.get('action')=='start' and (engine.active or avatar.is_busy() or
            ground.status()['phase']=='capturing' or calibration.status()['phase'] in ('capturing','solving') or
            engine.replay_details.status()['busy']):
            return jsonify(error='운동·복기 생성·보정이 끝난 뒤 테스트를 시작해 주세요.'),409
        try:return jsonify(diagnostic.command(payload.get('action'),payload.get('mode')))
        except ValueError as exc:return jsonify(error=str(exc)),409
    @app.get('/api/stereo/test/<sid>/<filename>')
    def test_file(sid,filename):
        import re
        if not re.fullmatch(r'[0-9]{8}-[0-9]{6}-[a-f0-9]{8}',sid) or filename not in ('camera0.avi','camera1.avi','result.json','timestamps.jsonl','observations.json','calibration.json'):
            return jsonify(error='지원하지 않는 파일'),404
        return send_from_directory(root/'data/stereo_tests'/sid,filename,as_attachment=True)
    @app.get('/api/stereo/floor')
    def floor_status():return jsonify(ground.status())
    @app.post('/api/stereo/floor')
    def floor_command():
        payload=request.get_json(silent=True)
        if diagnostic.busy() and request.path!='/api/stereo/test':return jsonify(error='진단 테스트가 끝난 뒤 진행해 주세요.'),409
        if not isinstance(payload,dict):return jsonify(error='JSON 요청이 필요합니다.'),400
        if payload.get('action')=='start' and engine.active:return jsonify(error='운동을 종료한 뒤 바닥을 측정해 주세요.'),409
        if payload.get('action')=='start' and calibration.status()['phase'] in ('capturing','solving'):
            return jsonify(error='카메라 보정이 끝난 뒤 바닥을 측정해 주세요.'),409
        try:return jsonify(ground.command(payload.get('action'),payload.get('confirmed_floor') is True))
        except ValueError as exc:return jsonify(error=str(exc)),409
    @app.get('/api/stereo/diagnostic/<int:camera_id>.jpg')
    def stereo_diagnostic(camera_id):
        if camera_id not in (0,1):return jsonify(error='지원하지 않는 카메라'),404
        try:return Response(engine.stereo.diagnostic_image(camera_id),mimetype='image/jpeg')
        except ValueError as exc:return jsonify(error=str(exc)),503
    @app.get('/api/stereo/calibration')
    def calibration_status():return jsonify(calibration.status())
    @app.post('/api/stereo/calibration')
    def calibration_command():
        payload=request.get_json(silent=True)
        if diagnostic.busy() and request.path!='/api/stereo/test':return jsonify(error='진단 테스트가 끝난 뒤 진행해 주세요.'),409
        if not isinstance(payload,dict):return jsonify(error='JSON 객체가 필요합니다.'),400
        if payload.get('action')=='start' and ground.status()['phase']=='capturing':
            return jsonify(error='바닥 측정이 끝난 뒤 카메라 보정을 시작해 주세요.'),409
        try:return jsonify(calibration.command(payload.get('action')))
        except ValueError as exc:return jsonify(error=str(exc)),409
    @app.get('/api/stereo/status')
    def stereo_status():
        try:
            response=requests.get('http://127.0.0.1:8080/status.json',timeout=(2,3))
            response.raise_for_status()
            state=response.json();state['calibration']=engine.stereo.status()
            return jsonify(state)
        except (requests.RequestException,ValueError):
            return jsonify(error='카메라 연결을 확인하고 있습니다.'),503
    @app.get('/api/stereo/rectified/<int:camera_id>/<kind>')
    def stereo_rectified(camera_id,kind):
        if camera_id not in (0,1) or kind not in ('photo.jpg','stream.mjpg'):
            return jsonify(error='지원하지 않는 카메라 경로'),404
        try:first=engine.stereo.rectified(camera_id)
        except ValueError as exc:return jsonify(error=str(exc)),503
        if kind=='photo.jpg':return Response(first[1],mimetype='image/jpeg',headers={'X-Rectified':'true'})
        def stream():
            previous=None;last=time.monotonic()
            while time.monotonic()-last<3:
                try:
                    sequence,jpeg,at=engine.stereo.rectified(camera_id)
                except ValueError:return
                if sequence!=previous:
                    previous=sequence;last=time.monotonic()
                    header=f'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\nX-Frame-Sequence: {sequence}\r\nX-Frame-Age-Ms: {(last-at)*1000:.1f}\r\n\r\n'
                    yield header.encode()+jpeg+b'\r\n'
                time.sleep(.07)
        return Response(stream(),content_type='multipart/x-mixed-replace; boundary=frame')
    @app.get('/api/stereo/<int:camera_id>/<kind>')
    def stereo_image(camera_id,kind):
        if camera_id not in (0,1) or kind not in ('photo.jpg','stream.mjpg'):
            return jsonify(error='지원하지 않는 카메라 경로'),404
        path='stream' if kind=='stream.mjpg' else 'photo.jpg'
        try:
            response=requests.get(f'http://127.0.0.1:8080/camera/{camera_id}/{path}',
                                  stream=kind=='stream.mjpg',timeout=(2,5))
            response.raise_for_status()
        except requests.RequestException:
            return jsonify(error='카메라 영상을 기다리고 있습니다.'),503
        if kind=='photo.jpg':
            with response:
                headers={k:v for k,v in response.headers.items() if k.lower().startswith('x-camera-')}
                return Response(response.content,mimetype='image/jpeg',headers=headers)
        def stream():
            try:
                yield from response.iter_content(chunk_size=16384)
            except requests.RequestException:
                return
            finally:
                response.close()
        return Response(stream(),content_type='multipart/x-mixed-replace; boundary=frame',
                        headers={'X-Accel-Buffering':'no'})
    @app.get('/api/state')
    def state():return jsonify(engine.snapshot())
    @app.get('/api/assistant/documents')
    def assistant_documents():return jsonify(documents=documents.listing())
    @app.get('/api/assistant/documents/<key>')
    def assistant_document(key):
        from .avatar import identifier
        import json
        try:
            path=documents.folder/(identifier(key)+'.json');data=json.loads(path.read_text())
            return Response(data['name']+'\n\n'+data['text'],content_type='text/plain; charset=utf-8')
        except (ValueError,OSError):return jsonify(error='자료가 없습니다.'),404
    @app.post('/api/assistant/documents')
    def assistant_document_upload():
        try:
            data=request.get_json()
            if not isinstance(data,dict):raise ValueError('잘못된 자료 요청입니다.')
            if data.get('action')=='delete':documents.remove(data.get('id'))
            else:documents.add(data.get('name',''),base64.b64decode(data.get('content',''),validate=True))
            return jsonify(documents=documents.listing())
        except (ValueError,TypeError,OSError) as error:return jsonify(error=str(error)),400
    @app.get('/health')
    def health():return jsonify(ok=True,project='exercise_agent',camera=engine.camera.status(),
        compute={'vision':engine.hardware['vision'],'renderer':engine.hardware['renderer'],
                 'pose_models':engine.model_names,
                 'gpu':getattr(avatar.renderer,'name',None),'render_ms':getattr(avatar.renderer,'last_ms',None)})
    @app.get('/camera.jpg')
    def camera():
        data=engine.camera.preview()
        return Response(data,mimetype='image/jpeg') if data else ('새 영상을 기다리고 있습니다.',503)
    @app.get('/analysis.jpg')
    def analysis():
        with engine.lock:data=engine.analysis_jpeg
        return Response(data,mimetype='image/jpeg') if data else ('관절을 확인하고 있습니다.',503)
    @app.get('/video.mjpg')
    def video():
        view=request.args.get('view','analysis')
        if view not in ('live','analysis'):return jsonify(error='지원하지 않는 영상 보기'),400
        return Response(frames(engine,view),content_type='multipart/x-mixed-replace; boundary=frame',
                        headers={'X-Accel-Buffering':'no'})
    @app.post('/api/action')
    def action():
        data=request.get_json();
        if not isinstance(data,dict):return jsonify(error='잘못된 요청'),400
        if data.get('action') in ('start','resume') and diagnostic.busy():return jsonify(error='진단 테스트가 끝난 뒤 운동을 시작해 주세요.'),409
        if data.get('action') in ('start','resume') and ground.status()['phase']=='capturing':
            return jsonify(error='바닥 측정이 끝나면 판을 치우고 운동을 시작해 주세요.'),409
        if data.get('action')=='start' and avatar.is_busy():return jsonify(error='3D 복기 생성이 끝나면 새 운동을 시작할 수 있어요.'),409
        try:return jsonify(engine.action(data.get('action'),data))
        except (ValueError,TypeError) as exc:return jsonify(error=str(exc)),400
    @app.post('/api/chat')
    def chat():
        data=request.get_json()
        if not isinstance(data,dict):return jsonify(error='잘못된 요청'),400
        try:
            with engine.lock:
                if avatar.is_busy():return jsonify(error='3D 복기가 완성되면 질문을 이어갈 수 있어요.'),409
                return jsonify(engine.chat(data.get('text'),data.get('reply_mode','careful')))
        except ValueError as exc:return jsonify(error=str(exc)),400
        except RuntimeError as exc:return jsonify(error=str(exc)),409
    @app.get('/api/avatar/profile')
    def avatar_profile():return jsonify(avatar.profile())
    @app.post('/api/avatar/profile')
    def avatar_profile_save():
        data=request.get_json()
        if not isinstance(data,dict):return jsonify(error='잘못된 요청'),400
        try:return jsonify(avatar.save_profile(data))
        except ValueError as exc:return jsonify(error=str(exc)),400
    @app.post('/api/avatar/capture')
    def avatar_capture():
        data=request.get_json()
        if not isinstance(data,dict):return jsonify(error='잘못된 요청'),400
        try:return jsonify(avatar.capture(data.get('view')))
        except ValueError as exc:return jsonify(error=str(exc)),400
        except RuntimeError as exc:return jsonify(error=str(exc)),503
    @app.post('/api/avatar/replay')
    def avatar_replay_start():
        if diagnostic.busy():return jsonify(error='진단 테스트가 끝난 뒤 복기를 생성해 주세요.'),409
        data=request.get_json()
        if not isinstance(data,dict):return jsonify(error='잘못된 요청'),400
        try:return jsonify(avatar.start(data.get('session_id'),replace=data.get('replace',False)))
        except ValueError as exc:return jsonify(error=str(exc)),400
    @app.get('/api/avatar/replay/<sid>')
    def avatar_replay_status(sid):
        try:return jsonify(avatar.status(sid))
        except ValueError as exc:return jsonify(error=str(exc)),400
    @app.get('/api/avatar/replay/<sid>/frame.jpg')
    def avatar_replay_image(sid):
        try:
            jpeg=avatar.image(sid,int(request.args.get('frame','0')),float(request.args.get('yaw','0')),
                              float(request.args.get('pitch','10')),float(request.args.get('zoom','1')))
            return Response(jpeg,mimetype='image/jpeg')
        except (ValueError,TypeError) as exc:return jsonify(error=str(exc)),400
        except RuntimeError as exc:return jsonify(error=str(exc)),503
    @app.get('/api/avatar/replay/<sid>/stream.mjpg')
    def avatar_replay_stream(sid):
        try:
            stream=avatar.stream(sid,int(request.args.get('frame','0')),float(request.args.get('yaw','0')),
                                 float(request.args.get('pitch','10')),float(request.args.get('zoom','1')),
                                 float(request.args.get('speed','1')))
            return Response(stream,content_type='multipart/x-mixed-replace; boundary=frame',headers={'X-Accel-Buffering':'no'})
        except (ValueError,TypeError) as exc:return jsonify(error=str(exc)),400
        except RuntimeError as exc:return jsonify(error=str(exc)),503
    @app.get('/api/avatar/replay/<sid>/source.jpg')
    def avatar_replay_source(sid):
        try:
            jpeg=avatar.source_image(sid,int(request.args.get('frame','0')),int(request.args.get('camera','0')),request.args.get('overlay','0')=='1')
            return Response(jpeg,mimetype='image/jpeg',headers={'Cache-Control':'no-store'})
        except (ValueError,TypeError,OSError) as exc:return jsonify(error=str(exc)),400
    return app

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    logging.getLogger('werkzeug').setLevel(logging.WARNING)
    if hasattr(os,'sched_getaffinity') and {4,5,6,7}.issubset(os.sched_getaffinity(0)):os.sched_setaffinity(0,{4,5,6,7})
    app=create_app(args.root)
    import signal
    def shutdown(signum,frame):
        app.extensions['engine'].checkpoint();raise SystemExit(0)
    signal.signal(signal.SIGTERM,shutdown);signal.signal(signal.SIGINT,shutdown)
    app.run(host='127.0.0.1',port=8090,threaded=True,use_reloader=False)

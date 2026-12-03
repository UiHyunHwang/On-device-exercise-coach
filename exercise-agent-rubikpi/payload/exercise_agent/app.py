import argparse,base64,json,logging,os,secrets,socket,threading,time
from collections import deque
from contextlib import ExitStack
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
    voice_lock=threading.Lock()
    voice_session=None
    feedback_lock=threading.Lock()
    pending_feedback=deque()
    feedback_worker_running=False
    feedback_speaking=False

    def expire_voice_session():
        nonlocal voice_session
        if voice_session and voice_session['expires'] is not None and time.monotonic()>=voice_session['expires']:
            voice_session['transport'].close()
            voice_session=None

    def speak_pending_feedback():
        nonlocal feedback_worker_running,feedback_speaking
        while True:
            with feedback_lock:
                if not pending_feedback:
                    feedback_worker_running=False
                    return
                cue=pending_feedback.popleft()
            text,epoch,mode,phase,queued_at=cue
            with voice_lock:
                expire_voice_session()
                if voice_session:
                    continue
                with engine.lock:
                    current_phase=engine.workout.phase if engine.workout else None
                    if (engine.quiet or time.monotonic()-queued_at>5 or
                            (epoch,mode,phase)!=(engine.epoch,engine.mode,current_phase)):
                        continue
                feedback_speaking=True
            try:
                with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as connection:
                    connection.settimeout(25)
                    connection.connect(str(root/'runtime/voice.sock'))
                    connection.sendall(b'feedback\n'+json.dumps(text).encode()+b'\n')
                    with connection.makefile('rb') as response:
                        result=json.loads(response.readline(16384))
                    if not result.get('played'):
                        raise RuntimeError(result.get('error','Playback did not finish.'))
            except (OSError,ValueError,RuntimeError) as error:
                app.logger.warning('Workout speech unavailable: %s',error)
            finally:
                with voice_lock:
                    feedback_speaking=False

    def queue_workout_feedback(text,epoch,mode,phase):
        nonlocal feedback_worker_running
        with feedback_lock:
            now=time.monotonic()
            while pending_feedback and now-pending_feedback[0][-1]>5:
                pending_feedback.popleft()
            pending_feedback.append((text,epoch,mode,phase,now))
            if not feedback_worker_running:
                feedback_worker_running=True
                threading.Thread(target=speak_pending_feedback,daemon=True).start()

    engine.speak_workout_feedback=queue_workout_feedback
    engine.camera_work_pending=lambda: (diagnostic.status()['phase'] in ('countdown','recording') or
        ground.status()['phase']=='capturing' or calibration.status()['phase']=='capturing')
    @app.before_request
    def local_origin():
        if request.method=='POST':
            origin=request.headers.get('Origin')
            if origin and urlparse(origin).netloc!=request.host:return jsonify(error='Requests from a different site are not allowed.'),403
            if not request.is_json:return jsonify(error='Send the request as JSON.'),415
            if request.path!='/api/assistant/documents' and (request.content_length or 0)>8192:
                return jsonify(error='The request is too large.'),413
    @app.before_request
    def camera_demand():
        stereo=request.path.startswith('/api/stereo')
        preview=stereo and (request.path.endswith(('.jpg','.mjpg')) or request.path=='/api/stereo/status')
        if preview or request.path in ('/stereo','/api/avatar/capture','/camera.jpg','/video.mjpg') or (stereo and request.method=='POST'):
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
        if diagnostic.busy() and request.path!='/api/stereo/test':return jsonify(error='Wait for the diagnostic test to finish.'),409
        if not isinstance(payload,dict):return jsonify(error='The request must contain a JSON object.'),400
        if payload.get('action')=='start' and (engine.active or avatar.is_busy() or
            ground.status()['phase']=='capturing' or calibration.status()['phase'] in ('capturing','solving') or
            engine.replay_details.status()['busy']):
            return jsonify(error='Finish the workout, replay generation or calibration before starting a test.'),409
        try:return jsonify(diagnostic.command(payload.get('action'),payload.get('mode')))
        except ValueError as exc:return jsonify(error=str(exc)),409
    @app.get('/api/stereo/test/<sid>/<filename>')
    def test_file(sid,filename):
        import re
        if not re.fullmatch(r'[0-9]{8}-[0-9]{6}-[a-f0-9]{8}',sid) or filename not in ('camera0.avi','camera1.avi','result.json','timestamps.jsonl','observations.json','calibration.json'):
            return jsonify(error='Unsupported file.'),404
        return send_from_directory(root/'data/stereo_tests'/sid,filename,as_attachment=True)
    @app.get('/api/stereo/floor')
    def floor_status():return jsonify(ground.status())
    @app.post('/api/stereo/floor')
    def floor_command():
        payload=request.get_json(silent=True)
        if diagnostic.busy() and request.path!='/api/stereo/test':return jsonify(error='Wait for the diagnostic test to finish.'),409
        if not isinstance(payload,dict):return jsonify(error='Send the request as JSON.'),400
        if payload.get('action')=='start' and engine.active:return jsonify(error='Finish the workout before measuring the floor.'),409
        if payload.get('action')=='start' and calibration.status()['phase'] in ('capturing','solving'):
            return jsonify(error='Finish camera calibration before measuring the floor.'),409
        try:return jsonify(ground.command(payload.get('action'),payload.get('confirmed_floor') is True))
        except ValueError as exc:return jsonify(error=str(exc)),409
    @app.get('/api/stereo/diagnostic/<int:camera_id>.jpg')
    def stereo_diagnostic(camera_id):
        if camera_id not in (0,1):return jsonify(error='Unsupported camera.'),404
        try:return Response(engine.stereo.diagnostic_image(camera_id),mimetype='image/jpeg')
        except ValueError as exc:return jsonify(error=str(exc)),503
    @app.get('/api/stereo/calibration')
    def calibration_status():return jsonify(calibration.status())
    @app.post('/api/stereo/calibration')
    def calibration_command():
        payload=request.get_json(silent=True)
        if diagnostic.busy() and request.path!='/api/stereo/test':return jsonify(error='Wait for the diagnostic test to finish.'),409
        if not isinstance(payload,dict):return jsonify(error='The request must contain a JSON object.'),400
        if payload.get('action')=='start' and ground.status()['phase']=='capturing':
            return jsonify(error='Finish the floor measurement before starting camera calibration.'),409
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
            return jsonify(error='Checking camera connections…'),503
    @app.get('/api/stereo/rectified/<int:camera_id>/<kind>')
    def stereo_rectified(camera_id,kind):
        if camera_id not in (0,1) or kind not in ('photo.jpg','stream.mjpg'):
            return jsonify(error='Unsupported camera path.'),404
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
            return jsonify(error='Unsupported camera path.'),404
        path='stream' if kind=='stream.mjpg' else 'photo.jpg'
        try:
            response=requests.get(f'http://127.0.0.1:8080/camera/{camera_id}/{path}',
                                  stream=kind=='stream.mjpg',timeout=(2,5))
            response.raise_for_status()
        except requests.RequestException:
            return jsonify(error='Waiting for camera footage…'),503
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
        except (ValueError,OSError):return jsonify(error='Document not found.'),404
    @app.post('/api/assistant/documents')
    def assistant_document_upload():
        try:
            data=request.get_json()
            if not isinstance(data,dict):raise ValueError('Invalid document request.')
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
        return Response(data,mimetype='image/jpeg') if data else ('Waiting for a new frame…',503)
    @app.get('/analysis.jpg')
    def analysis():
        with engine.lock:data=engine.analysis_jpeg
        return Response(data,mimetype='image/jpeg') if data else ('Checking joints…',503)
    @app.get('/video.mjpg')
    def video():
        view=request.args.get('view','analysis')
        if view not in ('live','analysis'):return jsonify(error='Unsupported camera view.'),400
        def preview():
            for frame in frames(engine,view):
                engine.request_camera_preview()
                yield frame
        return Response(preview(),content_type='multipart/x-mixed-replace; boundary=frame',
                        headers={'X-Accel-Buffering':'no'})
    @app.post('/api/action')
    def action():
        data=request.get_json();
        if not isinstance(data,dict):return jsonify(error='Invalid request.'),400
        if data.get('action') in ('start','resume') and diagnostic.busy():return jsonify(error='Finish the diagnostic test before starting a workout.'),409
        if data.get('action') in ('start','resume') and ground.status()['phase']=='capturing':
            return jsonify(error='After the floor measurement, remove the board and start your workout.'),409
        if data.get('action')=='start' and avatar.is_busy():return jsonify(error='You can start a new workout when the 3D replay is ready.'),409
        try:return jsonify(engine.action(data.get('action'),data))
        except (ValueError,TypeError) as exc:return jsonify(error=str(exc)),400
    @app.post('/api/chat')
    def chat():
        data=request.get_json()
        if not isinstance(data,dict):return jsonify(error='Invalid request.'),400
        try:
            with engine.lock:
                if avatar.is_busy():return jsonify(error='You can continue the conversation when the 3D replay is ready.'),409
                if data.get('delivery')=='speech':
                    if data.get('mode')!=engine.mode or engine.busy:
                        return jsonify(error='The coach is busy or the conversation changed.'),409
                    state=engine.chat(data.get('text'),'voice')
                    state['voice_epoch']=engine.epoch
                    return jsonify(state)
                return jsonify(engine.chat(data.get('text'),data.get('reply_mode','careful')))
        except ValueError as exc:return jsonify(error=str(exc)),400
        except RuntimeError as exc:return jsonify(error=str(exc)),409
    @app.get('/api/chat/voice-state')
    def voice_state():
        with engine.lock:
            return jsonify(mode=engine.mode,voice_epoch=engine.epoch,llm_busy=engine.busy,voice_history_turns=1,
                           messages=engine.messages[-40:])
    @app.post('/api/voice')
    def voice():
        nonlocal voice_session
        data=request.get_json(silent=True)
        action=data.get('action') if isinstance(data,dict) else None
        if action not in ('start','stop','cancel'):
            return jsonify(error='Hold Space to record, then release it to send.'),400
        with voice_lock:
            expire_voice_session()
            if action=='start':
                if voice_session:
                    return jsonify(error='A voice turn is already in progress.'),409
                if feedback_speaking:
                    return jsonify(error='The coach is speaking. Hold Space again after the cue.'),409
                with engine.lock:
                    if engine.busy or avatar.is_busy():
                        return jsonify(error='Wait for the current task to finish.'),409
                    if engine.mode in ('home','summary'):
                        engine.action('consult',{})
                    mode=engine.mode
                    if mode not in ('consult','workout'):
                        return jsonify(error='Open the coach or workout screen first.'),409
                try:
                    with ExitStack() as transport:
                        connection=transport.enter_context(socket.socket(socket.AF_UNIX,socket.SOCK_STREAM))
                        connection.settimeout(5)
                        connection.connect(str(root/'runtime/voice.sock'))
                        response=transport.enter_context(connection.makefile('rb'))
                        connection.sendall(f'{mode}\n'.encode())
                        result=json.loads(response.readline(16384))
                        if not result.get('recording'):
                            return jsonify(error=result.get('error','Recording could not start.')),422
                        hold_seconds=result['max_hold_seconds']
                        token=secrets.token_hex(16)
                        voice_session=dict(token=token,expires=time.monotonic()+hold_seconds,
                                           connection=connection,response=response,transport=transport.pop_all())
                except (OSError,ValueError):
                    return jsonify(error='The board voice service is unavailable.'),503
                return jsonify(token=token,max_hold_seconds=hold_seconds)
            session=voice_session
            if not session or session['expires'] is None or data.get('token')!=session['token']:
                return jsonify(error='There is no active recording for this key press.'),409
            session['expires']=None
        try:
            with session['transport']:
                session['connection'].settimeout(160)
                session['connection'].sendall(f'{action}\n'.encode())
                result=json.loads(session['response'].readline(16384))
        except (OSError,ValueError):
            return jsonify(error='The board voice service could not finish this recording.'),503
        finally:
            with voice_lock:
                if voice_session is session:
                    voice_session=None
        return jsonify(result), (422 if result.get('error') else 200)
    @app.get('/api/avatar/profile')
    def avatar_profile():return jsonify(avatar.profile())
    @app.post('/api/avatar/profile')
    def avatar_profile_save():
        data=request.get_json()
        if not isinstance(data,dict):return jsonify(error='Invalid request.'),400
        try:return jsonify(avatar.save_profile(data))
        except ValueError as exc:return jsonify(error=str(exc)),400
    @app.post('/api/avatar/capture')
    def avatar_capture():
        data=request.get_json()
        if not isinstance(data,dict):return jsonify(error='Invalid request.'),400
        try:return jsonify(avatar.capture(data.get('view')))
        except ValueError as exc:return jsonify(error=str(exc)),400
        except RuntimeError as exc:return jsonify(error=str(exc)),503
    @app.post('/api/avatar/replay')
    def avatar_replay_start():
        if diagnostic.busy():return jsonify(error='Finish the diagnostic test before generating a replay.'),409
        data=request.get_json()
        if not isinstance(data,dict):return jsonify(error='Invalid request.'),400
        try:return jsonify(avatar.start(data.get('session_id'),replace=data.get('replace',False),number=data.get('set',1)))
        except ValueError as exc:return jsonify(error=str(exc)),400
    @app.get('/api/avatar/replay/<sid>/sets')
    def avatar_replay_sets(sid):
        try:return jsonify(avatar.recorded_sets(sid))
        except ValueError as exc:return jsonify(error=str(exc)),400
    @app.get('/api/avatar/replay/<sid>')
    def avatar_replay_status(sid):
        try:return jsonify(avatar.status(sid,request.args.get('set',1)))
        except ValueError as exc:return jsonify(error=str(exc)),400
    @app.get('/api/avatar/replay/<sid>/frame.jpg')
    def avatar_replay_image(sid):
        try:
            jpeg=avatar.image(sid,int(request.args.get('frame','0')),float(request.args.get('yaw','0')),
                              float(request.args.get('pitch','10')),float(request.args.get('zoom','1')),number=request.args.get('set',1))
            return Response(jpeg,mimetype='image/jpeg')
        except (ValueError,TypeError) as exc:return jsonify(error=str(exc)),400
        except RuntimeError as exc:return jsonify(error=str(exc)),503
    @app.get('/api/avatar/replay/<sid>/stream.mjpg')
    def avatar_replay_stream(sid):
        try:
            stream=avatar.stream(sid,int(request.args.get('frame','0')),float(request.args.get('yaw','0')),
                                 float(request.args.get('pitch','10')),float(request.args.get('zoom','1')),
                                 float(request.args.get('speed','1')),number=request.args.get('set',1))
            return Response(stream,content_type='multipart/x-mixed-replace; boundary=frame',headers={'X-Accel-Buffering':'no'})
        except (ValueError,TypeError) as exc:return jsonify(error=str(exc)),400
        except RuntimeError as exc:return jsonify(error=str(exc)),503
    @app.get('/api/avatar/replay/<sid>/source.jpg')
    def avatar_replay_source(sid):
        try:
            jpeg=avatar.source_image(sid,int(request.args.get('frame','0')),int(request.args.get('camera','0')),request.args.get('overlay','0')=='1',number=request.args.get('set',1))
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

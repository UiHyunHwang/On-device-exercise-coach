"""Reviewed answer cards, paraphrased from primary sources on 2026-11-24.

The small local LLM selects IDs; it cannot invent exercise prescriptions.
"""
NHS='https://www.nhs.uk/live-well/exercise/strength-exercises/'
STRENGTH='https://www.nhs.uk/live-well/exercise/how-to-improve-strength-flexibility/'
MAYO='https://www.mayoclinic.org/healthy-lifestyle/fitness/in-depth/weight-training/art-20045842?p=1&pg=1'
CARDS={
 'beginner':{'title':'Getting started with exercise','url':NHS,'source':'NHS · Strength exercises',
  'text':'Start slowly and stay within a comfortable range. Add repetitions as you gain confidence. Choose a pace that suits you rather than matching someone else’s rep count.'},
 'squat':{'title':'Squat technique and depth','url':NHS,'source':'NHS · Mini squats',
  'text':'Start at a depth that feels comfortable. For the NHS mini squat, hold a stable chair, place your feet hip-width apart, slowly bend your knees and stand up again. Avoid forcing a deeper squat.'},
 'pushup':{'title':'Push-up technique and muscles used','url':'https://www.nasm.org/resource-center/exercise-library/push-up','source':'NASM · Push-Up',
  'text':'Push-ups work the chest and backs of the arms and require a stable torso. Place your hands slightly wider than shoulder-width apart. Keep a straight line from head to heels as you bend and extend your elbows. Avoid letting your lower back sag or bouncing out of the movement.'},
 'easier_pushup':{'title':'An easier way to practice push-ups','url':NHS,'source':'NHS · Wall push-ups',
  'text':'If floor push-ups are difficult, try wall push-ups. Stand about an arm’s length from the wall with your hands at chest height. Keep your back straight as you slowly bend and extend your arms. This app counts floor push-ups.'},
 'frequency':{'title':'Weekly strength training','url':STRENGTH,'source':'NHS · Strength and flexibility',
  'text':'Adults are generally advised to train all major muscle groups on at least two days a week. Build up gradually over several weeks. A suitable amount may vary with health conditions or injuries.'},
 'reps':{'title':'Sets and reps','url':STRENGTH,'source':'NHS · Strength and flexibility',
  'text':'One complete movement is a rep. A group of reps is a set. The NHS gives two or more sets of 8–12 reps as an example. Start at a level that fits your health and experience.'},
 'rest':{'title':'Rest between sessions','url':MAYO,'source':'Mayo Clinic · Strength training',
  'text':'Give muscles time to recover after a hard workout. Mayo Clinic suggests taking a rest day or alternating muscle groups to avoid training the same muscles on consecutive days.'},
 'breathing':{'title':'Breathing during exercise','url':MAYO,'source':'Mayo Clinic · Strength training',
  'text':'Avoid holding your breath for long periods during strength training. A common approach is to breathe out as you lift and in as you lower. Move at a pace that allows comfortable breathing.'},
 'warmup':{'title':'Warming up','url':MAYO,'source':'Mayo Clinic · Strength training',
  'text':'Prepare for strength training with light aerobic activity. Mayo Clinic suggests warming up for about 5–10 minutes with an activity such as brisk walking. Adjust the intensity to how you feel.'},
 'app_angles':{'title':'Camera placement, joint angles and rep counting','url':None,'source':'How the app counts reps',
  'text':'Place the camera to one side with your whole body in view. A straight joint is about 180° and the angle decreases as it bends. A squat at or below 135° or a push-up at or below 130° counts when you return to at least 160°. The app’s target is 100° or less. Your appropriate depth may differ.'}
}
FOLLOWUPS={'exercise':'Would you like to start with squats or push-ups?',
           'experience':'Are you new to exercise or have you been training for a while?',
           'none':''}

def render_selection(selection):
    ids=selection.get('ids',[]) if isinstance(selection,dict) else []
    ids=list(dict.fromkeys(i for i in ids if isinstance(i,str) and i in CARDS))[:2] if isinstance(ids,list) else []
    if not ids:return 'The available sources do not provide enough information to answer accurately. I can help with squat and push-up technique, training frequency, rest or warm-ups.',[]
    answer='\n\n'.join(CARDS[i]['text'] for i in ids)
    key=selection.get('followup','none');followup=FOLLOWUPS.get(key,'') if isinstance(key,str) else ''
    if followup:answer+='\n\n'+followup
    refs=[{'title':CARDS[i]['source'],'url':CARDS[i]['url']} for i in ids if CARDS[i]['url']]
    return answer,refs

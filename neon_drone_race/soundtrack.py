"""Original synthesized score with a separate gate chime for each pilot."""
import subprocess
import numpy as np
from record import scores, races, MEDIA

rate = 44100
audio = np.zeros((round(51.7*rate),2))
rng = np.random.default_rng(9)


def note(start, duration, pitch, volume, pan=.5, kind='tone'):
    i = round(start*rate)
    t = np.arange(min(round(duration*rate),len(audio)-i))/rate
    phase = 2*np.pi*pitch*t
    env = np.minimum(t*250,1)*np.exp(-4*t/duration)
    wave = np.sin(phase)+.24*np.sin(2*phase)
    if kind == 'kick':
        wave = np.sin(phase+14*(1-np.exp(-45*t)))
    if kind == 'hat':
        wave = rng.normal(size=len(t))
    audio[i:i+len(t)] += (env*wave*volume)[:,None]*np.sqrt([1-pan,pan])


for j in range(248):
    start = j*.2
    root = [55,43.654,65.406,48.999][j//16%4]
    if j%4 == 0 or j%8 == 5:
        note(start,.45,52,.54,kind='kick')
    if j%4 == 2:
        note(start,.22,0,.13,kind='hat')
    if j%2:
        note(start,.08,0,.055,kind='hat')
    if j%4 in [0,3]:
        note(start,.56,root,.34)
    fifth = [1,1.5,2,3,2,1.5,4,3][j%8]
    note(start,.48,root*2*fifth,.105,.25 if j%2 else .75)
    note(start+.3,.55,root*2*fifth,.04,.75 if j%2 else .25)

offset = 0
for r,heat in zip(races,scores):
    step = r['ticks']/20
    for k,f,p in zip(heat,[660,825,990],[.1,.5,.9]):
        for i,points in enumerate(heat[k]):
            if points:
                note(offset+step*(i+1),.29,f,.06,p)
        note(offset+step*24+p,.95,f/2,.18,p)
    offset += step*24+2

subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(MEDIA/'race.mp4'),
                '-f','f32le','-ar',str(rate),'-ac','2','-i','-','-c:v','copy',
                '-c:a','aac','-b:a','192k','-movflags','+faststart',str(MEDIA/'championship.mp4')],
               input=np.tanh(audio).astype('<f4').tobytes(),check=True)

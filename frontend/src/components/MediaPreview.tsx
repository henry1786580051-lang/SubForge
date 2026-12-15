"use client";

import { useEffect, useRef, useState } from "react";
import { Icon } from "./Icon";
import { readAudioPreview } from "@/lib/useCueAudio";
import { useAppStore } from "@/store/appStore";

// A small, original media stack. Only the audio preview below depicts real samples.
export function MediaStack() {
  return <svg className="media-stack" viewBox="0 0 176 112" aria-hidden="true">
    <defs>
      <linearGradient id="paper" x2="0" y2="1"><stop stopColor="var(--paper-top)"/><stop offset="1" stopColor="var(--paper-bottom)"/></linearGradient>
      <linearGradient id="film" x2=".75" y2="1"><stop stopColor="var(--ink-top)"/><stop offset="1" stopColor="var(--ink-bottom)"/></linearGradient>
    </defs>
    <g transform="rotate(-13 67 58)" className="sheet-back">
      <rect x="23" y="23" width="92" height="65" rx="12" fill="url(#paper)" stroke="var(--border)"/>
      <path d="M35 40h36M35 47h24M35 61h50M35 68h27" stroke="var(--text-muted)" strokeWidth="3.8" opacity=".48" strokeLinecap="round"/>
    </g>
    <g transform="rotate(9 111 56)" className="sheet-front">
      <rect x="61" y="16" width="94" height="70" rx="13" fill="url(#film)" stroke="var(--border)"/>
      <rect x="62" y="17" width="92" height="68" rx="12" fill="none" stroke="#ffffff" strokeOpacity=".25"/>
      <g stroke="white" strokeWidth="3.9" strokeLinecap="round">
        {[5,13,22,12,28,39,20,11,24,15,5].map((h,i)=><path key={i} d={`M${76+i*6.4} ${51-h/2}v${h}`}/>)}
      </g>
    </g>
    <g className="caption-strip">
      <rect x="51" y="71" width="77" height="27" rx="9" fill="url(#paper)" stroke="var(--border)"/>
      <path d="M62 81h11m6 0h31M62 88h28m6 0h20" stroke="var(--accent)" strokeWidth="3.5" strokeLinecap="round"/>
    </g>
  </svg>;
}

type Sample = { buffer:AudioBuffer; levels:number[] };
function waveform(buffer:AudioBuffer) {
  const channel = buffer.getChannelData(0);
  const count = Math.min(172,channel.length);
  const samples = Array.from({length:count},(_,i)=>{
    const start = Math.floor(channel.length*i/count), end = Math.floor(channel.length*(i+1)/count);
    let energy = 0;
    for(let n=start;n<end;n++) energy+=channel[n]*channel[n];
    return Math.sqrt(energy/(end-start));
  });
  const scale = Math.max(.03,...samples);
  return samples.map(p=>Math.max(2,Math.pow(p/scale,.85)*74));
}

const time = (sec:number) => [Math.floor(sec/60),Math.floor(sec%60)].map(n=>String(n).padStart(2,"0")).join(":");

export function MediaPreview({path,seconds}:{path:string;seconds:number}) {
  const [sample,setSample]=useState<Sample>();
  const [position,setPosition]=useState(0);
  const [playing,setPlaying]=useState(false);
  const source=useRef<AudioBufferSourceNode | null>(null);
  const audio=useRef<AudioContext | null>(null);
  const offset=useRef(0);
  const frame=useRef(0);
  useEffect(()=>{
    const controller = new AbortController();
    const length = Math.min(30000,Math.round(seconds*1000));
    if (length>0) {
      void readAudioPreview(path,{start_ms:0,duration_ms:length},controller.signal)
        .then(data=>new OfflineAudioContext(1,1,24000).decodeAudioData(data))
        .then(buffer=>{ if (!controller.signal.aborted && buffer.length) setSample({buffer,levels:waveform(buffer)}); })
        .catch(()=>{ /* Preview is optional and never blocks transcription. */ });
    }
    return ()=>{
      controller.abort(); cancelAnimationFrame(frame.current);
      const current=source.current;
      source.current=null; current?.stop();
      void audio.current?.close(); audio.current=null;
    };
  },[path,seconds]);
  if (!sample) return null;
  const {buffer,levels}=sample;
  const length = buffer.duration;
  function stop() {
    cancelAnimationFrame(frame.current);
    const current=source.current;
    source.current=null; current?.stop();
    setPlaying(false);
  }
  function play(at:number) {
    stop();
    try {
      const context=audio.current ??= new AudioContext();
      void context.resume();
      const node=context.createBufferSource();
      source.current=node; node.buffer=buffer; node.connect(context.destination);
      offset.current=at-context.currentTime;
      node.onended=()=>{
        node.disconnect();
        if (node!==source.current) return;
        cancelAnimationFrame(frame.current);
        source.current=null; setPlaying(false); setPosition(0);
      };
      node.start(0,at); setPlaying(true);
      const tick=()=>{
        setPosition(Math.min(length,context.currentTime+offset.current));
        frame.current=requestAnimationFrame(tick);
      };
      tick();
    } catch {
      stop();
      useAppStore.getState().setError("无法播放这段预览，请检查音频输出。");
    }
  }
  const bars = levels.map((h,i)=>`M${i*4+2} ${40-h/2}v${h}`).join("");
  return <section className="media-preview" aria-label="原声预览">
    <div className="preview-timeline">
      <svg viewBox={`0 0 ${levels.length*4} 80`} preserveAspectRatio="none" aria-hidden="true">
        <defs><clipPath id="elapsed"><rect x="0" y="0" height="80" width={levels.length*4*position/length}/></clipPath></defs>
        <g strokeWidth={2.45} strokeLinecap="round" fill="none">
          <path d={bars} stroke="var(--wave)"/>
          <path d={bars} stroke="var(--accent)" clipPath="url(#elapsed)"/>
        </g>
      </svg>
      <span className="playhead" style={{left:position/length*100+"%"}}/>
      <input type="range" min="0" step="0.01" max={length} value={position} aria-label="试听位置" aria-valuetext={time(position)}
        onChange={e=>{const at=e.currentTarget.valueAsNumber; setPosition(at); if (playing) play(at);}}/>
    </div>
    <div className="preview-controls">
      <button aria-pressed={playing} onClick={()=>playing?stop():play(position>=length?0:position)}>
        <Icon icon={playing?"solar:pause-circle-bold":"solar:play-circle-bold"} width={24}/>
        {playing?"暂停":"试听原声"}
      </button>
      <span>{time(position)} <i>/</i> {time(length)}</span>
    </div>
  </section>;
}

// PulseView.jsx — Remote Photoplethysmography Health Metrics Dashboard
// Self-contained single-file React application

import React, { useState, useEffect, useRef, useCallback } from 'react';
import {
  Sun, Moon, Heart, Activity, Upload, Camera,
  CheckCircle, Info, AlertTriangle, ArrowRight,
  ChevronRight, Shield, Zap, X, Circle
} from 'lucide-react';
import {
  LineChart, Line, BarChart, Bar, AreaChart, Area,
  RadarChart, Radar, PolarGrid, PolarAngleAxis, PolarRadiusAxis,
  XAxis, YAxis, CartesianGrid, Tooltip as RechartTooltip,
  ResponsiveContainer, ReferenceLine, ReferenceArea, Cell
} from 'recharts';

// ─── View Keys ────────────────────────────────────────────────────────────────

const V = { LANDING: 'landing', SCAN: 'scan', PATIENT: 'patient', CLINICAL: 'clinical' };

// ─── Color Helper (for recharts — CSS vars don't work in SVG attributes) ─────

const col = (dark) => ({
  accent:       dark ? '#14FFEC' : '#0D7377',
  accentDim:    dark ? 'rgba(20,255,236,0.18)' : 'rgba(13,115,119,0.15)',
  safe:         dark ? '#3ECFA0' : '#2D9B6F',
  warning:      '#E8A838',
  unsafe:       dark ? '#E05252' : '#C0392B',
  text:         dark ? '#E8EDF5' : '#1A1A2E',
  muted:        dark ? '#8892A4' : '#6B7280',
  surface:      dark ? '#111827' : '#F4F6F9',
  card:         dark ? '#151E2D' : '#FFFFFF',
  border:       dark ? 'rgba(255,255,255,0.07)' : 'rgba(0,0,0,0.07)',
  borderStrong: dark ? 'rgba(255,255,255,0.15)' : 'rgba(0,0,0,0.13)',
});

// ─── Mock Data ────────────────────────────────────────────────────────────────

const M = {
  hr: 87,        hrStatus: 'safe',
  rmssd: 52,     rmssdStatus: 'safe',
  sdnn: 61,      sdnnStatus: 'safe',
  pnn50: 28.4,
  ibiMean: 689,  ibiStd: 61,
  respRate: 16,  respStatus: 'safe',
  apgBa: -1.18,
  rmHr: 87.3,    posHr: 84.4, divergence: 2.9, reliable: true,
};

// Realistic BVP: 300 points, fs=30, fundamental ~1.45 Hz (87 bpm)
const BVP_DATA = (() => {
  const f1 = 1.45;
  return Array.from({ length: 300 }, (_, i) => {
    const t = i / 30;
    const v =
      0.70 * Math.sin(2 * Math.PI * f1 * t) +
      0.20 * Math.sin(4 * Math.PI * f1 * t) +
      0.08 * Math.sin(6 * Math.PI * f1 * t) +
      0.03 * Math.sin(8 * Math.PI * f1 * t) +
      (Math.random() - 0.5) * 0.06;
    return { t: +t.toFixed(2), bvp: +v.toFixed(4) };
  });
})();

// Mock PSD: 0–3 Hz, sharp peak at 1.45 Hz
const PSD_DATA = (() =>
  Array.from({ length: 151 }, (_, i) => {
    const f = +(i * 3 / 150).toFixed(3);
    const d = f - 1.45;
    const p = Math.exp(-d * d / 0.008) * 100 + Math.exp(-f * f / 0.3) * 4 + Math.random() * 1.2;
    return { freq: f, power: +p.toFixed(2) };
  })
)();

// HRV Radar — normalised 0–100
const RADAR_DATA = [
  { metric: 'HR',      value: 48 },
  { metric: 'RMSSD',   value: 52 },
  { metric: 'SDNN',    value: 61 },
  { metric: 'pNN50',   value: 28 },
  { metric: 'Resp',    value: 53 },
];

// Patient bar chart — % through normal range
const BAR_DATA = [
  { name: 'Heart Rate',    pct: 68, ok: true },
  { name: 'HRV (RMSSD)',   pct: 64, ok: true },
  { name: 'Resp Rate',     pct: 50, ok: true },
  { name: 'Blood Press.',  pct: 0,  ok: false },
];

// ─── Global Style Injection ───────────────────────────────────────────────────

const injectStyles = (dark) => {
  let el = document.getElementById('pv-css');
  if (!el) { el = document.createElement('style'); el.id = 'pv-css'; document.head.appendChild(el); }
  el.textContent = `
    @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=IBM+Plex+Sans:wght@300;400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    html, body { height: 100%; }
    :root {
      --bg:       ${dark ? '#0A0F1E' : '#FFFFFF'};
      --surface:  ${dark ? '#111827' : '#F4F6F9'};
      --card:     ${dark ? '#151E2D' : '#FFFFFF'};
      --accent:   ${dark ? '#14FFEC' : '#0D7377'};
      --accent2:  ${dark ? '#8892A4' : '#14274E'};
      --safe:     ${dark ? '#3ECFA0' : '#2D9B6F'};
      --safe-bg:  ${dark ? 'rgba(62,207,160,0.1)' : 'rgba(45,155,111,0.08)'};
      --warn:     #E8A838;
      --warn-bg:  rgba(232,168,56,0.1);
      --err:      ${dark ? '#E05252' : '#C0392B'};
      --err-bg:   ${dark ? 'rgba(224,82,82,0.1)' : 'rgba(192,57,43,0.08)'};
      --text:     ${dark ? '#E8EDF5' : '#1A1A2E'};
      --muted:    ${dark ? '#8892A4' : '#6B7280'};
      --border:   ${dark ? 'rgba(255,255,255,0.07)' : 'rgba(0,0,0,0.07)'};
      --bdst:     ${dark ? 'rgba(255,255,255,0.14)' : 'rgba(0,0,0,0.13)'};
      --shadow:   ${dark ? '0 2px 16px rgba(0,0,0,0.45)' : '0 2px 14px rgba(0,0,0,0.07)'};
      --shadowlg: ${dark ? '0 8px 40px rgba(0,0,0,0.55)' : '0 8px 36px rgba(0,0,0,0.12)'};
      --skeleton-base:      ${dark ? '#1a2234' : '#e8edf5'};
      --skeleton-highlight: ${dark ? '#243048' : '#f4f6f9'};
    }
    body { background: var(--bg); color: var(--text); font-family: 'IBM Plex Sans', system-ui, sans-serif; -webkit-font-smoothing: antialiased; }
    ::-webkit-scrollbar { width: 5px; } ::-webkit-scrollbar-track { background: transparent; } ::-webkit-scrollbar-thumb { background: var(--bdst); border-radius: 3px; }
    @keyframes viewIn { from { opacity:0; transform:translateY(10px); } to { opacity:1; transform:translateY(0); } }
    .view-in { animation: viewIn 0.38s cubic-bezier(0.22,1,0.36,1) both; }
    @keyframes blob1 { 0%,100%{transform:translate(0,0) scale(1);} 40%{transform:translate(-18px,22px) scale(1.03);} 70%{transform:translate(14px,-14px) scale(0.97);} }
    @keyframes blob2 { 0%,100%{transform:translate(0,0);} 35%{transform:translate(20px,14px);} 65%{transform:translate(-12px,-18px);} }
    @keyframes blob3 { 0%,100%{transform:translate(0,0) scale(1);} 50%{transform:translate(-8px,10px) scale(1.02);} }
    .blob1 { position:absolute; border-radius:50%; width:65%; height:70%; top:-25%; left:-15%; background:${dark?'radial-gradient(ellipse,rgba(20,255,236,0.055) 0%,transparent 65%)':'radial-gradient(ellipse,rgba(13,115,119,0.08) 0%,transparent 65%)'}; animation:blob1 16s ease-in-out infinite; pointer-events:none; }
    .blob2 { position:absolute; border-radius:50%; width:55%; height:60%; bottom:-15%; right:-10%; background:${dark?'radial-gradient(ellipse,rgba(62,207,160,0.04) 0%,transparent 65%)':'radial-gradient(ellipse,rgba(45,155,111,0.06) 0%,transparent 65%)'}; animation:blob2 20s ease-in-out infinite; pointer-events:none; }
    .blob3 { position:absolute; border-radius:50%; width:40%; height:40%; top:25%; right:10%; background:${dark?'radial-gradient(ellipse,rgba(20,39,78,0.55) 0%,transparent 65%)':'radial-gradient(ellipse,rgba(20,39,78,0.04) 0%,transparent 65%)'}; animation:blob3 24s ease-in-out infinite; pointer-events:none; }
    @keyframes tipIn { from{opacity:0;transform:translateX(-50%) translateY(5px);} to{opacity:1;transform:translateX(-50%) translateY(0);} }
    @keyframes tipInB { from{opacity:0;transform:translateX(-50%) translateY(-5px);} to{opacity:1;transform:translateX(-50%) translateY(0);} }
    @keyframes shimmer { from { background-position: 200% 0; } to { background-position: -200% 0; } }
    @keyframes recPulse { 0%,100%{opacity:1;} 50%{opacity:0.3;} }
    .rec-dot { animation: recPulse 1.1s ease-in-out infinite; }
    @keyframes toploader {
      0%   { width: 0%;   opacity: 1; }
      60%  { width: 75%;  opacity: 1; }
      80%  { width: 85%;  opacity: 1; }
      100% { width: 95%;  opacity: 1; }
    }
    @keyframes toploaderFade {
      0%   { width: 100%; opacity: 1; }
      100% { width: 100%; opacity: 0; }
    }
    .toploader-bar {
      position: fixed;
      top: 0; left: 0;
      height: 3px;
      background: var(--accent);
      z-index: 9999;
      box-shadow: 0 0 8px var(--accent);
      pointer-events: none;
    }
    .toploader-bar.loading {
      animation: toploader 15s cubic-bezier(0.1, 0.05, 0.0, 1.0) forwards;
    }
    .toploader-bar.done {
      animation: toploaderFade 0.4s ease forwards;
    }
  `;
};

// ─── Top Loader ──────────────────────────────────────────────────────────────

const TopLoader = ({ isLoading }) => {
  const [phase, setPhase] = useState('idle');
  useEffect(() => {
    if (isLoading) {
      setPhase('loading');
    } else if (phase === 'loading') {
      setPhase('done');
      const t = setTimeout(() => setPhase('idle'), 450);
      return () => clearTimeout(t);
    }
  }, [isLoading]);
  if (phase === 'idle') return null;
  return <div className={`toploader-bar ${phase}`} />;
};

// ─── Skeleton ─────────────────────────────────────────────────────────────────

const Skeleton = ({ width = '100%', height = 20, borderRadius = 4 }) => (
  <div style={{
    width, height, borderRadius,
    background: 'var(--skeleton-base)',
    backgroundImage: 'linear-gradient(90deg, var(--skeleton-base) 0%, var(--skeleton-highlight) 50%, var(--skeleton-base) 100%)',
    backgroundSize: '200% 100%',
    animation: 'shimmer 1.5s infinite',
  }} />
);

// ─── Tooltip ──────────────────────────────────────────────────────────────────

const Tooltip = ({ content, children, block = false }) => {
  const [vis, setVis] = useState(false);
  const [above, setAbove] = useState(true);
  const ref = useRef(null);

  const enter = () => {
    if (ref.current) {
      const r = ref.current.getBoundingClientRect();
      setAbove(r.top > 170);
    }
    setVis(true);
  };

  return (
    <div
      ref={ref}
      onMouseEnter={enter}
      onMouseLeave={() => setVis(false)}
      style={{ position: 'relative', display: block ? 'block' : 'inline-flex', alignItems: 'center' }}
    >
      {children}
      {vis && (
        <div style={{
          position: 'absolute',
          [above ? 'bottom' : 'top']: 'calc(100% + 9px)',
          left: '50%',
          transform: 'translateX(-50%)',
          background: 'var(--surface)',
          border: '1px solid var(--bdst)',
          borderRadius: 4,
          padding: '9px 13px',
          maxWidth: 220,
          minWidth: 140,
          fontSize: 12,
          lineHeight: 1.58,
          color: 'var(--text)',
          boxShadow: 'var(--shadowlg)',
          zIndex: 1000,
          pointerEvents: 'none',
          whiteSpace: 'normal',
          fontFamily: "'IBM Plex Sans', sans-serif",
          fontWeight: 400,
          animation: `${above ? 'tipIn' : 'tipInB'} 0.28s ease both`,
        }}>
          {content}
        </div>
      )}
    </div>
  );
};

// ─── Dark Mode Toggle ─────────────────────────────────────────────────────────

const Toggle = ({ dark, onToggle }) => (
  <button
    onClick={onToggle}
    aria-label="Toggle dark mode"
    style={{
      width: 46, height: 24, borderRadius: 12,
      border: 'none', cursor: 'pointer',
      background: dark ? 'var(--accent)' : 'var(--bdst)',
      position: 'relative',
      transition: 'background 0.3s ease',
      outline: 'none', flexShrink: 0,
    }}
  >
    <div style={{
      position: 'absolute', top: 2,
      left: dark ? 22 : 2,
      width: 20, height: 20, borderRadius: '50%',
      background: dark ? '#0A0F1E' : '#fff',
      transition: 'left 0.3s cubic-bezier(0.22,1,0.36,1)',
      display: 'flex', alignItems: 'center', justifyContent: 'center',
      boxShadow: '0 1px 4px rgba(0,0,0,0.28)',
    }}>
      {dark ? <Moon size={10} color="#14FFEC" /> : <Sun size={10} color="#E8A838" />}
    </div>
  </button>
);

// ─── Badge ────────────────────────────────────────────────────────────────────

const Badge = ({ status, label }) => {
  const MAP = {
    safe:    { bg: 'var(--safe-bg)',  color: 'var(--safe)',   text: label || 'Normal'      },
    warning: { bg: 'var(--warn-bg)',  color: 'var(--warn)',   text: label || 'Borderline'  },
    unsafe:  { bg: 'var(--err-bg)',   color: 'var(--err)',    text: label || 'Abnormal'    },
    soon:    { bg: 'rgba(13,115,119,0.1)', color: 'var(--accent)', text: label || 'Coming Soon' },
    rel:     { bg: 'var(--safe-bg)',  color: 'var(--safe)',   text: label || 'Reliable'    },
    unrel:   { bg: 'var(--err-bg)',   color: 'var(--err)',    text: label || 'Unreliable'  },
  };
  const s = MAP[status] || MAP.safe;
  return (
    <span style={{
      display: 'inline-block', padding: '2px 8px', borderRadius: 2,
      fontSize: 10.5, fontWeight: 600, letterSpacing: '0.05em',
      background: s.bg, color: s.color, textTransform: 'uppercase',
    }}>
      {s.text}
    </span>
  );
};

// ─── Header ───────────────────────────────────────────────────────────────────

const Header = ({ dark, onToggle, current, onNav }) => {
  const navBtn = (view, label) => (
    <button
      key={view}
      onClick={() => onNav(view)}
      style={{
        background: current === view ? 'var(--surface)' : 'transparent',
        border: current === view ? '1px solid var(--bdst)' : '1px solid transparent',
        borderRadius: 4, color: current === view ? 'var(--text)' : 'var(--muted)',
        fontSize: 13, fontWeight: current === view ? 500 : 400,
        padding: '5px 13px', cursor: 'pointer',
        fontFamily: "'IBM Plex Sans', sans-serif",
        transition: 'all 0.18s ease', whiteSpace: 'nowrap',
      }}
    >
      {label}
    </button>
  );

  return (
    <header style={{
      position: 'sticky', top: 0, zIndex: 50,
      background: 'var(--bg)', borderBottom: '1px solid var(--border)',
      backdropFilter: 'blur(14px)', WebkitBackdropFilter: 'blur(14px)',
    }}>
      <div style={{
        maxWidth: 1200, margin: '0 auto', padding: '0 24px',
        height: 60, display: 'flex', alignItems: 'center', gap: 20,
      }}>
        <div
          onClick={() => onNav(V.LANDING)}
          style={{
            fontFamily: "'DM Serif Display', serif", fontSize: 20,
            color: 'var(--text)', display: 'flex', alignItems: 'center',
            gap: 8, cursor: 'pointer', flexShrink: 0,
          }}
        >
          <Heart size={18} color="var(--accent)" strokeWidth={2} />
          PulseView
        </div>
        <div style={{ flex: 1 }} />
        <nav style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
          {navBtn(V.PATIENT,   'Patient View')}
          {navBtn(V.CLINICAL,  'Clinical View')}
          <div style={{ width: 1, height: 20, background: 'var(--border)', margin: '0 4px' }} />
          <Toggle dark={dark} onToggle={onToggle} />
        </nav>
      </div>
    </header>
  );
};

// ─── Metric Card ──────────────────────────────────────────────────────────────

const MetricCard = ({ label, value, unit, status, tooltip, isLoading }) => {
  const [hover, setHover] = useState(false);
  return (
    <Tooltip content={tooltip} block>
      <div
        onMouseEnter={() => setHover(true)}
        onMouseLeave={() => setHover(false)}
        style={{
          background: 'var(--card)', border: '1px solid var(--border)',
          borderRadius: 4, padding: '26px 28px',
          boxShadow: hover ? 'var(--shadowlg)' : 'var(--shadow)',
          transform: hover ? 'translateY(-3px)' : 'translateY(0)',
          transition: 'box-shadow 0.22s ease, transform 0.22s ease',
          cursor: 'help', height: '100%',
        }}
      >
        <div style={{
          fontSize: 11, color: 'var(--muted)', fontWeight: 600,
          letterSpacing: '0.07em', textTransform: 'uppercase', marginBottom: 14,
        }}>
          {label}
        </div>

        {isLoading ? (
          <div style={{ marginBottom: 14 }}>
            <Skeleton height={48} width={120} />
          </div>
        ) : value !== null ? (
          <div style={{
            fontFamily: "'IBM Plex Mono', monospace",
            fontSize: 40, fontWeight: 500, color: 'var(--text)',
            marginBottom: 14, lineHeight: 1, letterSpacing: '-0.02em',
          }}>
            {value}
            <span style={{ fontSize: 16, fontWeight: 400, color: 'var(--muted)', marginLeft: 6 }}>
              {unit}
            </span>
          </div>
        ) : (
          <div style={{
            fontFamily: "'IBM Plex Mono', monospace",
            fontSize: 36, fontWeight: 400, color: 'var(--muted)',
            marginBottom: 14, lineHeight: 1,
          }}>
            — / —
            <span style={{ fontSize: 15, marginLeft: 6 }}>mmHg</span>
          </div>
        )}

        {isLoading ? <Skeleton height={20} width={60} /> : <Badge status={status} />}
      </div>
    </Tooltip>
  );
};

// ─── InfoTip ──────────────────────────────────────────────────────────────────

const InfoTip = ({ content }) => (
  <Tooltip content={content}>
    <Info size={13} color="var(--muted)" style={{ cursor: 'help', flexShrink: 0 }} />
  </Tooltip>
);

// ─── Section Heading ──────────────────────────────────────────────────────────

const SectionHead = ({ title, tip }) => (
  <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 20 }}>
    <span style={{
      fontSize: 11, fontWeight: 700, letterSpacing: '0.07em',
      textTransform: 'uppercase', color: 'var(--muted)',
    }}>
      {title}
    </span>
    {tip && <InfoTip content={tip} />}
  </div>
);

// ─── LANDING VIEW ─────────────────────────────────────────────────────────────

const LandingView = ({ dark, onToggle, onNav }) => {
  const C = col(dark);
  const steps = [
    { n: '01', title: 'Record', icon: <Camera size={22} color={C.accent} />, desc: 'Position your face in frame with even, diffuse lighting. Remain still for 60 seconds — no special equipment required.' },
    { n: '02', title: 'Analyse', icon: <Zap size={22} color={C.accent} />, desc: 'Our AI model detects imperceptible colour changes in your skin driven by blood pulsing through facial capillaries.' },
    { n: '03', title: 'Results', icon: <CheckCircle size={22} color={C.accent} />, desc: 'Receive heart rate, HRV metrics (RMSSD, SDNN, pNN50), respiratory rate, and signal quality — all from video.' },
  ];

  const PrimaryBtn = ({ onClick, children }) => (
    <button
      onClick={onClick}
      onMouseEnter={e => { e.currentTarget.style.opacity = '0.88'; e.currentTarget.style.transform = 'translateY(-2px)'; }}
      onMouseLeave={e => { e.currentTarget.style.opacity = '1'; e.currentTarget.style.transform = 'translateY(0)'; }}
      style={{
        display: 'inline-flex', alignItems: 'center', gap: 10,
        background: C.accent, color: dark ? '#0A0F1E' : '#fff',
        border: 'none', borderRadius: 4, padding: '13px 26px',
        fontSize: 15, fontWeight: 600, cursor: 'pointer',
        fontFamily: "'IBM Plex Sans', sans-serif", letterSpacing: '0.01em',
        transition: 'opacity 0.2s, transform 0.2s',
        boxShadow: dark ? '0 4px 24px rgba(20,255,236,0.22)' : '0 4px 20px rgba(13,115,119,0.28)',
      }}
    >
      {children}
    </button>
  );

  return (
    <div className="view-in" style={{ minHeight: '100vh', background: 'var(--bg)' }}>
      <header style={{ position: 'sticky', top: 0, zIndex: 50, background: 'var(--bg)', borderBottom: '1px solid var(--border)' }}>
        <div style={{ maxWidth: 1200, margin: '0 auto', padding: '0 24px', height: 60, display: 'flex', alignItems: 'center', gap: 20 }}>
          <div style={{ fontFamily: "'DM Serif Display', serif", fontSize: 20, color: 'var(--text)', display: 'flex', alignItems: 'center', gap: 8 }}>
            <Heart size={18} color={C.accent} strokeWidth={2} /> PulseView
          </div>
          <div style={{ flex: 1 }} />
          <nav style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
            {[{ v: V.PATIENT, l: 'Patient View' }, { v: V.CLINICAL, l: 'Clinical View' }].map(({ v, l }) => (
              <button key={v} onClick={() => onNav(v)} style={{ background: 'none', border: 'none', color: 'var(--muted)', fontSize: 13, cursor: 'pointer', fontFamily: "'IBM Plex Sans', sans-serif", padding: '5px 13px', borderRadius: 4 }}>{l}</button>
            ))}
            <div style={{ width: 1, height: 20, background: 'var(--border)', margin: '0 4px' }} />
            <Toggle dark={dark} onToggle={onToggle} />
          </nav>
        </div>
      </header>

      {/* Hero */}
      <section style={{ position: 'relative', overflow: 'hidden', minHeight: '88vh', display: 'flex', alignItems: 'center' }}>
        <div className="blob1" /><div className="blob2" /><div className="blob3" />
        <div style={{ maxWidth: 1200, margin: '0 auto', padding: '72px 24px', position: 'relative', zIndex: 2, width: '100%' }}>
          <div style={{ maxWidth: 660 }}>
            <div style={{
              display: 'inline-flex', alignItems: 'center', gap: 7,
              background: 'var(--surface)', border: '1px solid var(--border)',
              borderRadius: 4, padding: '4px 13px', marginBottom: 32,
              fontSize: 11, color: C.accent, fontWeight: 600,
              letterSpacing: '0.07em', textTransform: 'uppercase',
            }}>
              <Activity size={11} /> Remote Photoplethysmography
            </div>
            <h1 style={{
              fontFamily: "'DM Serif Display', serif",
              fontSize: 'clamp(44px, 7vw, 78px)',
              lineHeight: 1.04, color: 'var(--text)',
              marginBottom: 28, letterSpacing: '-0.025em',
            }}>
              Your heart,{' '}
              <span style={{ color: C.accent }}>seen through</span>
              <br />your face.
            </h1>
            <p style={{ fontSize: 17.5, lineHeight: 1.72, color: 'var(--muted)', marginBottom: 16, maxWidth: 510 }}>
              Remote photoplethysmography (rPPG) detects the pulse of blood through your face using subtle, imperceptible colour changes in your skin — visible only to computer vision.
            </p>
            <p style={{ fontSize: 15.5, lineHeight: 1.72, color: 'var(--muted)', marginBottom: 52, maxWidth: 510 }}>
              No wearables. No contact. Just your face, a camera, and sixty seconds.
            </p>
            <div style={{ display: 'flex', gap: 14, flexWrap: 'wrap' }}>
              <PrimaryBtn onClick={() => onNav(V.SCAN)}>
                <ArrowRight size={16} style={{ marginLeft: -2 }} /> Begin Scan
              </PrimaryBtn>
              <button
                onClick={() => onNav(V.PATIENT)}
                style={{
                  display: 'inline-flex', alignItems: 'center', gap: 10,
                  background: 'transparent', color: C.accent,
                  border: `1px solid ${C.accent}`, borderRadius: 4,
                  padding: '13px 26px', fontSize: 15, fontWeight: 600,
                  cursor: 'pointer', fontFamily: "'IBM Plex Sans', sans-serif",
                  letterSpacing: '0.01em',
                }}
              >
                See Example Results
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* How it works */}
      <section style={{ background: 'var(--surface)', padding: '84px 24px' }}>
        <div style={{ maxWidth: 1200, margin: '0 auto' }}>
          <h2 style={{ fontFamily: "'DM Serif Display', serif", fontSize: 34, color: 'var(--text)', marginBottom: 8 }}>How it works</h2>
          <p style={{ color: 'var(--muted)', fontSize: 15, marginBottom: 48 }}>From recording to results in three steps.</p>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 20 }}>
            {steps.map((s) => (
              <div key={s.n} style={{ background: 'var(--card)', border: '1px solid var(--border)', borderRadius: 4, padding: '30px 28px', boxShadow: 'var(--shadow)' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 20 }}>
                  <span style={{ fontFamily: "'IBM Plex Mono', monospace", fontSize: 11, color: C.accent, fontWeight: 500, letterSpacing: '0.1em' }}>{s.n}</span>
                  {s.icon}
                </div>
                <h3 style={{ fontSize: 17, fontWeight: 600, marginBottom: 10, color: 'var(--text)' }}>{s.title}</h3>
                <p style={{ fontSize: 14, lineHeight: 1.68, color: 'var(--muted)' }}>{s.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* What you need + Disclaimer */}
      <section style={{ padding: '84px 24px', background: 'var(--bg)' }}>
        <div style={{ maxWidth: 1200, margin: '0 auto', display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))', gap: 56 }}>
          <div>
            <h2 style={{ fontFamily: "'DM Serif Display', serif", fontSize: 28, color: 'var(--text)', marginBottom: 24 }}>What you need</h2>
            <ul style={{ listStyle: 'none', display: 'flex', flexDirection: 'column', gap: 13 }}>
              {['Good, even lighting on your face', 'A stable front-facing camera', 'Face the camera directly throughout', 'Stay as still as possible', 'Avoid strong backlighting or shadows'].map((it, i) => (
                <li key={i} style={{ display: 'flex', alignItems: 'flex-start', gap: 10, fontSize: 15, color: 'var(--muted)', lineHeight: 1.55 }}>
                  <CheckCircle size={15} color={C.safe} style={{ flexShrink: 0, marginTop: 2 }} />
                  {it}
                </li>
              ))}
            </ul>
          </div>
          <div>
            <h2 style={{ fontFamily: "'DM Serif Display', serif", fontSize: 28, color: 'var(--text)', marginBottom: 24 }}>Important notice</h2>
            <div style={{ borderLeft: `3px solid ${C.warning}`, background: 'var(--warn-bg)', borderRadius: '0 4px 4px 0', padding: '20px 22px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 12 }}>
                <AlertTriangle size={15} color={C.warning} />
                <span style={{ fontSize: 10.5, fontWeight: 700, color: C.warning, letterSpacing: '0.07em', textTransform: 'uppercase' }}>Medical Disclaimer</span>
              </div>
              <p style={{ fontSize: 14, lineHeight: 1.72, color: 'var(--text)' }}>
                For reference only. Values generated by PulseView are <strong>not clinically validated</strong>. This tool is not FDA approved and <strong>cannot be used for medical diagnosis</strong>. Always consult a qualified healthcare professional for medical concerns.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* Footer CTA */}
      <section style={{ background: 'var(--surface)', padding: '64px 24px', textAlign: 'center', borderTop: '1px solid var(--border)' }}>
        <h2 style={{ fontFamily: "'DM Serif Display', serif", fontSize: 30, color: 'var(--text)', marginBottom: 14 }}>Ready to begin?</h2>
        <p style={{ color: 'var(--muted)', marginBottom: 32, fontSize: 15 }}>The scan takes approximately 60 seconds.</p>
        <PrimaryBtn onClick={() => onNav(V.SCAN)}><ArrowRight size={16} /> Begin Scan</PrimaryBtn>
      </section>
    </div>
  );
};

// ─── SCAN VIEW ────────────────────────────────────────────────────────────────

const ScanView = ({ dark, onToggle, onNav, scanError, setScanResult, setIsLoading, setScanError }) => {
  const C = col(dark);
  const [dropHover, setDropHover] = useState(false);
  const [isDragOver, setIsDragOver] = useState(false);
  const [selectedFile, setSelectedFile] = useState(null);
  const fileInputRef = useRef(null);

  // Webcam state
  const [stream, setStream] = useState(null);
  const [mediaRecorder, setMediaRecorder] = useState(null);
  const [recordedChunks, setRecordedChunks] = useState([]);
  const [recording, setRecording] = useState(false);
  const [recordedBlob, setRecordedBlob] = useState(null);
  const [recordingTime, setRecordingTime] = useState(0);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [webcamActive, setWebcamActive] = useState(false);
  const timerRef = useRef(null);
  const liveVideoRef = useRef(null);
  const chunksRef = useRef([]);

  // Wire live video to stream
  useEffect(() => {
    if (liveVideoRef.current && stream) {
      liveVideoRef.current.srcObject = stream;
    }
  }, [stream, webcamActive]);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
      if (stream) stream.getTracks().forEach(t => t.stop());
    };
  }, [stream]);

  const handleFileSelect = (file) => {
    if (file && file.type.startsWith('video/')) {
      setSelectedFile(file);
      setRecordedBlob(null);
      setPreviewUrl(null);
    }
  };

  const onDragOver = (e) => { e.preventDefault(); setIsDragOver(true); };
  const onDragLeave = () => setIsDragOver(false);
  const onDrop = (e) => {
    e.preventDefault();
    setIsDragOver(false);
    const file = e.dataTransfer.files[0];
    handleFileSelect(file);
  };

  const startWebcam = async () => {
    try {
      const s = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      setStream(s);
      setWebcamActive(true);
      setRecordedBlob(null);
      setPreviewUrl(null);
      chunksRef.current = [];
      setRecordedChunks([]);
    } catch (err) {
      setScanError('Camera access denied: ' + err.message);
    }
  };

  const stopCamera = () => {
    if (stream) stream.getTracks().forEach(t => t.stop());
    setStream(null);
    setWebcamActive(false);
    setRecording(false);
    setRecordingTime(0);
    if (timerRef.current) clearInterval(timerRef.current);
  };

  const startRecording = () => {
    if (!stream) return;
    chunksRef.current = [];
    const mr = new MediaRecorder(stream, { mimeType: 'video/webm' });
    mr.ondataavailable = (e) => { if (e.data.size > 0) chunksRef.current.push(e.data); };
    mr.onstop = () => {
      const blob = new Blob(chunksRef.current, { type: 'video/webm' });
      const url = URL.createObjectURL(blob);
      setRecordedBlob(blob);
      setPreviewUrl(url);
      setWebcamActive(false);
      if (stream) stream.getTracks().forEach(t => t.stop());
      setStream(null);
    };
    mr.start(200);
    setMediaRecorder(mr);
    setRecording(true);
    setRecordingTime(0);
    timerRef.current = setInterval(() => {
      setRecordingTime(t => {
        if (t + 1 >= 90) { mr.stop(); clearInterval(timerRef.current); setRecording(false); return 90; }
        return t + 1;
      });
    }, 1000);
  };

  const stopRecording = () => {
    if (mediaRecorder && mediaRecorder.state !== 'inactive') mediaRecorder.stop();
    if (timerRef.current) clearInterval(timerRef.current);
    setRecording(false);
  };

  const resetWebcam = () => {
    stopCamera();
    setRecordedBlob(null);
    setPreviewUrl(null);
    setRecordingTime(0);
    chunksRef.current = [];
  };

  const handleAnalyse = async () => {
    const fileToSend = selectedFile || recordedBlob;
    if (!fileToSend) return;

    setIsLoading(true);
    setScanError(null);
    setScanResult(null);
    onNav(V.PATIENT);

    const fd = new FormData();
    fd.append('video', fileToSend, selectedFile ? selectedFile.name : 'recording.webm');

    try {
      const res = await fetch('http://localhost:8000/analyse', { method: 'POST', body: fd });
      if (!res.ok) throw new Error(`Server error ${res.status}: ${res.statusText}`);
      const data = await res.json();
      setScanResult(data);
    } catch (err) {
      setScanError(err.message);
      onNav(V.SCAN);
    } finally {
      setIsLoading(false);
    }
  };

  const hasFile = !!(selectedFile || recordedBlob);
  const fmtSize = (b) => b < 1024 * 1024 ? `${(b / 1024).toFixed(1)} KB` : `${(b / 1024 / 1024).toFixed(1)} MB`;

  return (
    <div className="view-in" style={{ minHeight: '100vh', background: 'var(--bg)' }}>
      <Header dark={dark} onToggle={onToggle} current={null} onNav={onNav} />
      <div style={{ maxWidth: 580, margin: '0 auto', padding: '72px 24px', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 28 }}>
        <div style={{ textAlign: 'center' }}>
          <h1 style={{ fontFamily: "'DM Serif Display', serif", fontSize: 36, color: 'var(--text)', marginBottom: 10 }}>Upload or Record</h1>
          <p style={{ color: 'var(--muted)', fontSize: 15, lineHeight: 1.65 }}>Provide a facial video to begin the rPPG analysis pipeline.</p>
        </div>

        {/* Error banner */}
        {scanError && (
          <div style={{
            width: '100%', borderLeft: '3px solid var(--err)', background: 'var(--err-bg)',
            borderRadius: '0 4px 4px 0', padding: '14px 16px',
            display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 12,
          }}>
            <div>
              <div style={{ fontSize: 11, fontWeight: 700, color: 'var(--err)', letterSpacing: '0.06em', textTransform: 'uppercase', marginBottom: 4 }}>Analysis Failed</div>
              <div style={{ fontSize: 13, color: 'var(--text)', lineHeight: 1.5 }}>{scanError}</div>
            </div>
            <button onClick={() => setScanError(null)} style={{ background: 'none', border: 'none', cursor: 'pointer', color: 'var(--muted)', flexShrink: 0, padding: 2 }}>
              <X size={14} />
            </button>
          </div>
        )}

        {/* File drop zone */}
        <input
          ref={fileInputRef}
          type="file"
          accept="video/*"
          style={{ display: 'none' }}
          onChange={(e) => handleFileSelect(e.target.files[0])}
        />
        <div
          onMouseEnter={() => setDropHover(true)}
          onMouseLeave={() => setDropHover(false)}
          onDragOver={onDragOver}
          onDragLeave={onDragLeave}
          onDrop={onDrop}
          onClick={() => fileInputRef.current?.click()}
          style={{
            width: '100%', border: `2px dashed ${isDragOver ? C.accent : dropHover ? C.accent : C.borderStrong}`,
            borderRadius: 4, padding: '40px 40px', textAlign: 'center',
            cursor: 'pointer', background: isDragOver ? (dark ? 'rgba(20,255,236,0.04)' : 'rgba(13,115,119,0.03)') : 'var(--surface)',
            transition: 'border-color 0.2s ease, background 0.2s ease',
          }}
        >
          <Upload size={34} color="var(--muted)" style={{ marginBottom: 14 }} />
          {selectedFile ? (
            <>
              <p style={{ fontSize: 15, color: 'var(--text)', fontWeight: 500, marginBottom: 4 }}>{selectedFile.name}</p>
              <p style={{ fontSize: 12, color: 'var(--muted)' }}>{fmtSize(selectedFile.size)} · Click to change</p>
            </>
          ) : (
            <>
              <p style={{ fontSize: 16, color: 'var(--text)', fontWeight: 500, marginBottom: 6 }}>Drop a video file here</p>
              <p style={{ fontSize: 13, color: 'var(--muted)', marginBottom: 18 }}>MP4, MOV, AVI · up to 200 MB · 60 seconds minimum</p>
              <button
                onClick={(e) => { e.stopPropagation(); fileInputRef.current?.click(); }}
                style={{ background: 'var(--card)', border: '1px solid var(--bdst)', borderRadius: 4, padding: '7px 18px', fontSize: 13, color: 'var(--text)', cursor: 'pointer', fontFamily: "'IBM Plex Sans', sans-serif" }}
              >
                Browse files
              </button>
            </>
          )}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 14, width: '100%', color: 'var(--muted)', fontSize: 13 }}>
          <div style={{ flex: 1, height: 1, background: 'var(--border)' }} />
          or
          <div style={{ flex: 1, height: 1, background: 'var(--border)' }} />
        </div>

        {/* Webcam section */}
        {!webcamActive && !recordedBlob && (
          <button
            onClick={startWebcam}
            style={{
              width: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 10,
              background: 'var(--surface)', border: '1px solid var(--bdst)', borderRadius: 4,
              padding: '13px 22px', fontSize: 14, color: 'var(--text)',
              cursor: 'pointer', fontFamily: "'IBM Plex Sans', sans-serif", fontWeight: 500,
            }}
          >
            <Camera size={17} color={C.accent} /> Use Webcam
          </button>
        )}

        {/* Live camera preview */}
        {webcamActive && (
          <div style={{ width: '100%', display: 'flex', flexDirection: 'column', gap: 12 }}>
            <div style={{ width: '100%', borderRadius: 4, overflow: 'hidden', background: '#000', position: 'relative' }}>
              <video
                ref={liveVideoRef}
                autoPlay muted playsInline
                style={{ width: '100%', display: 'block', maxHeight: 280, objectFit: 'cover' }}
              />
              {recording && (
                <div style={{
                  position: 'absolute', top: 12, left: 12,
                  display: 'flex', alignItems: 'center', gap: 7,
                  background: 'rgba(0,0,0,0.65)', borderRadius: 4, padding: '5px 11px',
                }}>
                  <div className="rec-dot" style={{ width: 8, height: 8, borderRadius: '50%', background: '#E05252' }} />
                  <span style={{ fontFamily: "'IBM Plex Mono', monospace", fontSize: 12, color: '#fff' }}>
                    REC {recordingTime}s
                  </span>
                </div>
              )}
            </div>
            <div style={{ display: 'flex', gap: 10 }}>
              {!recording ? (
                <>
                  <button
                    onClick={startRecording}
                    style={{
                      flex: 1, display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 8,
                      background: C.accent, color: dark ? '#0A0F1E' : '#fff',
                      border: 'none', borderRadius: 4, padding: '11px 18px', fontSize: 14, fontWeight: 600,
                      cursor: 'pointer', fontFamily: "'IBM Plex Sans', sans-serif",
                    }}
                  >
                    <Circle size={13} fill="currentColor" /> Start Recording
                  </button>
                  <button
                    onClick={stopCamera}
                    style={{
                      background: 'var(--surface)', border: '1px solid var(--bdst)', borderRadius: 4,
                      padding: '11px 16px', fontSize: 13, color: 'var(--muted)',
                      cursor: 'pointer', fontFamily: "'IBM Plex Sans', sans-serif",
                    }}
                  >
                    Stop Camera
                  </button>
                </>
              ) : (
                <button
                  onClick={stopRecording}
                  style={{
                    flex: 1, display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 8,
                    background: '#E05252', color: '#fff', border: 'none', borderRadius: 4,
                    padding: '11px 18px', fontSize: 14, fontWeight: 600,
                    cursor: 'pointer', fontFamily: "'IBM Plex Sans', sans-serif",
                  }}
                >
                  Stop Recording ({recordingTime}s / 90s)
                </button>
              )}
            </div>
          </div>
        )}

        {/* Recorded preview */}
        {recordedBlob && previewUrl && !webcamActive && (
          <div style={{ width: '100%', display: 'flex', flexDirection: 'column', gap: 10 }}>
            <video
              src={previewUrl}
              controls
              style={{ width: '100%', borderRadius: 4, maxHeight: 200, background: '#000' }}
            />
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
              <span style={{ fontSize: 13, color: 'var(--muted)', fontFamily: "'IBM Plex Mono', monospace" }}>
                ✓ Recording complete · {recordingTime}s · {fmtSize(recordedBlob.size)}
              </span>
              <button
                onClick={resetWebcam}
                style={{
                  background: 'none', border: '1px solid var(--bdst)', borderRadius: 4,
                  padding: '5px 12px', fontSize: 12, color: 'var(--muted)',
                  cursor: 'pointer', fontFamily: "'IBM Plex Sans', sans-serif",
                }}
              >
                Re-record
              </button>
            </div>
          </div>
        )}

        {/* Analyse button */}
        <button
          onClick={handleAnalyse}
          disabled={!hasFile}
          style={{
            width: '100%', background: hasFile ? C.accent : C.muted,
            color: dark ? '#0A0F1E' : '#fff', border: 'none', borderRadius: 4,
            padding: '14px 22px', fontSize: 15, fontWeight: 600,
            cursor: hasFile ? 'pointer' : 'not-allowed',
            fontFamily: "'IBM Plex Sans', sans-serif", letterSpacing: '0.01em',
            opacity: hasFile ? 1 : 0.45,
            transition: 'background 0.2s, opacity 0.2s',
          }}
        >
          Analyse
        </button>

        <p style={{ fontSize: 11.5, color: 'var(--muted)', textAlign: 'center', lineHeight: 1.6 }}>
          {hasFile ? 'Ready to analyse — click the button above.' : 'Upload a video or record with your webcam to begin.'}
        </p>
      </div>
    </div>
  );
};

// ─── PATIENT VIEW ─────────────────────────────────────────────────────────────

const PatientView = ({ dark, onToggle, onNav, isLoading, scanResult }) => {
  const C = col(dark);

  // Derive real values from scanResult when available
  const data = scanResult ? {
    hr: scanResult.hr_bpm ? scanResult.hr_bpm.toFixed(1) : '--',
    hrStatus: scanResult.hr_bpm ? (scanResult.hr_bpm < 60 ? 'warning' : scanResult.hr_bpm > 100 ? 'unsafe' : 'safe') : 'safe',
    rmssd: scanResult.rmssd ? scanResult.rmssd.toFixed(1) : '--',
    rmssdStatus: scanResult.rmssd ? (scanResult.rmssd < 20 ? 'warning' : scanResult.rmssd > 80 ? 'warning' : 'safe') : 'safe',
    respRate: scanResult.resp_rate_bpm ? scanResult.resp_rate_bpm.toFixed(1) : '--',
    respStatus: scanResult.resp_rate_bpm ? (scanResult.resp_rate_bpm < 12 ? 'warning' : scanResult.resp_rate_bpm > 20 ? 'warning' : 'safe') : 'safe',
    reliable: scanResult.reliable,
    divergence: scanResult.divergence ? scanResult.divergence.toFixed(1) : '--',
  } : null;

  const cards = [
    {
      label: 'Heart Rate',
      value: data ? data.hr : M.hr,
      unit: 'bpm',
      status: data ? data.hrStatus : M.hrStatus,
      tooltip: 'Heart rate is the number of times your heart beats per minute. A healthy resting rate for adults is 60–100 bpm. Lower rates often indicate better cardiovascular fitness.',
      isLoading,
    },
    {
      label: 'HRV (RMSSD)',
      value: data ? data.rmssd : M.rmssd,
      unit: 'ms',
      status: data ? data.rmssdStatus : M.rmssdStatus,
      tooltip: 'Heart Rate Variability (RMSSD) measures variation between consecutive heartbeats. Higher values generally indicate better cardiovascular health and greater stress resilience. Typical healthy range: 20–80 ms.',
      isLoading,
      experimental: true,
    },
    {
      label: 'Respiratory Rate',
      value: data ? data.respRate : M.respRate,
      unit: 'brpm',
      status: data ? data.respStatus : M.respStatus,
      tooltip: 'Respiratory rate is how many breaths you take per minute. Normal adult range at rest is 12–20 breaths per minute.',
      isLoading,
    },
    {
      label: 'Blood Pressure',
      value: null,
      unit: 'mmHg',
      status: 'soon',
      tooltip: 'Blood pressure estimation from facial video is under active development. This feature analyses photoplethysmography waveform morphology and is not yet validated for clinical use.',
      isLoading: false,
    },
  ];

  const BarTooltip = ({ active, payload }) => {
    if (!active || !payload?.length) return null;
    const e = payload[0].payload;
    return (
      <div style={{ background: 'var(--surface)', border: '1px solid var(--bdst)', borderRadius: 4, padding: '7px 11px', fontSize: 11, color: 'var(--text)', fontFamily: "'IBM Plex Sans', sans-serif" }}>
        <p style={{ fontWeight: 500 }}>{e.name}</p>
        <p style={{ color: C.accent }}>{e.ok ? `${e.pct}% through normal range` : 'Coming soon'}</p>
      </div>
    );
  };

  const scanTime = new Date();
  const timeStr = `${scanTime.toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' })} · ${scanTime.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' })}`;

  const isReliable = data ? data.reliable : M.reliable;

  return (
    <div className="view-in" style={{ minHeight: '100vh', background: 'var(--bg)' }}>
      <Header dark={dark} onToggle={onToggle} current={V.PATIENT} onNav={onNav} />
      <main style={{ maxWidth: 1100, margin: '0 auto', padding: '48px 24px' }}>
        <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', flexWrap: 'wrap', gap: 16, marginBottom: 40 }}>
          <div>
            <h1 style={{ fontFamily: "'DM Serif Display', serif", fontSize: 32, color: 'var(--text)', marginBottom: 6 }}>Your Results</h1>
            <p style={{ color: 'var(--muted)', fontSize: 14 }}>{timeStr}</p>
          </div>
          {isLoading ? (
            <Skeleton height={38} width={160} borderRadius={4} />
          ) : (
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, background: 'var(--safe-bg)', border: `1px solid ${C.safe}`, borderRadius: 4, padding: '8px 16px' }}>
              <CheckCircle size={15} color={C.safe} />
              <span style={{ fontSize: 13, fontWeight: 500, color: C.safe }}>Analysis Complete</span>
            </div>
          )}
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 18, marginBottom: 44 }}>
          {cards.map((c, i) => (
            <div key={c.label}>
              <MetricCard {...c} />
              {c.experimental && !isLoading && (
                <p style={{ fontSize: 11, color: 'var(--muted)', marginTop: 6, paddingLeft: 2 }}>
                  ⚠ HRV metrics are experimental
                </p>
              )}
            </div>
          ))}
        </div>

        <div style={{ background: 'var(--card)', border: '1px solid var(--border)', borderRadius: 4, padding: '26px 22px', boxShadow: 'var(--shadow)', marginBottom: 20 }}>
          <SectionHead title="Metrics vs Normal Range" tip="Percentage position through the healthy reference range for each metric. A midpoint (50%) indicates the value is at the centre of the normal band." />
          {isLoading ? (
            <Skeleton height={185} />
          ) : (
            <ResponsiveContainer width="100%" height={185}>
              <BarChart data={BAR_DATA} layout="vertical" margin={{ top: 0, right: 22, left: 86, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={C.border} horizontal={false} />
                <XAxis type="number" domain={[0, 100]} tickFormatter={v => `${v}%`}
                  tick={{ fontSize: 11, fill: C.muted, fontFamily: "'IBM Plex Mono', monospace" }} />
                <YAxis type="category" dataKey="name" width={86}
                  tick={{ fontSize: 12, fill: C.muted, fontFamily: "'IBM Plex Sans', sans-serif" }} />
                <RechartTooltip content={<BarTooltip />} cursor={{ fill: dark ? 'rgba(255,255,255,0.04)' : 'rgba(0,0,0,0.04)' }} />
                <ReferenceLine x={50} stroke={C.borderStrong} strokeDasharray="4 4" />
                <Bar dataKey="pct" radius={[0, 2, 2, 0]} maxBarSize={20}>
                  {BAR_DATA.map((e, i) => (
                    <Cell key={i} fill={e.ok ? C.accent : C.muted} fillOpacity={e.ok ? 0.82 : 0.28} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          )}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 14 }}>
          {isLoading ? (
            <Skeleton height={40} width={260} borderRadius={4} />
          ) : (
            <Tooltip content="Signal quality is determined by comparing the AI (RhythmMamba) heart rate estimate against a classical POS algorithm. A divergence under 10 BPM indicates reliable readings. Large divergence may reflect poor lighting, motion artefact, or uncommon skin tone characteristics.">
              <div style={{
                display: 'flex', alignItems: 'center', gap: 9,
                background: isReliable ? 'var(--safe-bg)' : 'var(--err-bg)',
                border: `1px solid ${isReliable ? C.safe : C.unsafe}`,
                borderRadius: 4, padding: '9px 16px', cursor: 'help',
              }}>
                <Shield size={15} color={isReliable ? C.safe : C.unsafe} />
                <span style={{ fontSize: 13, fontWeight: 500, color: isReliable ? C.safe : C.unsafe }}>
                  Signal Quality: {isReliable ? 'Reliable' : 'Unreliable'}
                </span>
                {isReliable
                  ? <CheckCircle size={13} color={C.safe} />
                  : <AlertTriangle size={13} color={C.unsafe} />
                }
                <Info size={12} color={isReliable ? C.safe : C.unsafe} style={{ opacity: 0.6 }} />
              </div>
            </Tooltip>
          )}
          <button
            onClick={() => onNav(V.CLINICAL)}
            style={{
              display: 'flex', alignItems: 'center', gap: 7,
              background: 'none', border: '1px solid var(--bdst)', borderRadius: 4,
              padding: '9px 16px', fontSize: 13, fontWeight: 500,
              color: 'var(--text)', cursor: 'pointer', fontFamily: "'IBM Plex Sans', sans-serif",
            }}
          >
            View Clinical Report <ChevronRight size={14} />
          </button>
        </div>
      </main>
    </div>
  );
};

// ─── CLINICAL VIEW ────────────────────────────────────────────────────────────

const ClinicalView = ({ dark, onToggle, onNav, isLoading, scanResult }) => {
  const C = col(dark);

  // Derived real values
  const sr = scanResult;

  const fullMetrics = [
    { label: 'Heart Rate',     value: sr ? (sr.hr_bpm != null ? sr.hr_bpm.toFixed(1) : '--') : `${M.hr}`,      unit: 'bpm', tip: 'HR — Instantaneous heart rate derived via FFT peak detection on the full concatenated BVP signal, bandpass filtered 0.75–2.5 Hz. Reported in beats per minute.' },
    { label: 'IBI Mean',       value: sr ? (sr.ibi_mean_ms != null ? sr.ibi_mean_ms.toFixed(0) : '--') : `${M.ibiMean}`, unit: 'ms', tip: 'IBI — Mean inter-beat interval in milliseconds. Computed as mean of successive R-R peak intervals from the bandpass-filtered BVP waveform.' },
    { label: 'IBI Std',        value: sr ? (sr.ibi_std_ms != null ? sr.ibi_std_ms.toFixed(1) : '--') : `${M.ibiStd}`, unit: 'ms', tip: 'Standard deviation of the IBI sequence in milliseconds. Equivalent to SDNN when computed over the full recording segment.' },
    { label: 'RMSSD',          value: sr ? (sr.rmssd != null ? sr.rmssd.toFixed(1) : '--') : `${M.rmssd}`,     unit: 'ms', tip: 'RMSSD — Root Mean Square of Successive Differences of NN intervals. Primary index of vagally-mediated HRV, reflecting parasympathetic nervous system activity.' },
    { label: 'SDNN',           value: sr ? (sr.sdnn != null ? sr.sdnn.toFixed(1) : '--') : `${M.sdnn}`,         unit: 'ms', tip: 'SDNN — Standard Deviation of all NN intervals. Global HRV index representing the cumulative effect of all cyclic components contributing to variability over the analysis window.' },
    { label: 'pNN50',          value: sr ? (sr.pnn50 != null ? sr.pnn50.toFixed(1) : '--') : `${M.pnn50}`,     unit: '%',  tip: 'pNN50 — Percentage of consecutive NN interval differences exceeding 50 ms. Sensitive to high-frequency (HF) vagal tone; decreases with stress and ageing.' },
    { label: 'Resp Rate',      value: sr ? (sr.resp_rate_bpm != null ? sr.resp_rate_bpm.toFixed(1) : '--') : `${M.respRate}`, unit: 'brpm', tip: 'Respiratory rate estimated via bandpass filtering the BVP at 0.1–0.5 Hz (respiratory sinus arrhythmia band). Peak detection on this filtered signal yields breath rate.' },
    { label: 'APG b/a Ratio',  value: sr ? (sr.apg_ba_ratio != null ? sr.apg_ba_ratio.toFixed(2) : '--') : `${M.apgBa}`, unit: '', tip: 'APG b/a — Amplitude ratio of the b-wave to a-wave of the Acceleration Plethysmogram (2nd derivative of BVP). Associated with arterial compliance and vascular ageing.' },
  ];

  // BVP data — real or mock
  const bvpData = sr?.bvp_signal
    ? (() => {
        const sig = sr.bvp_signal;
        const step = Math.max(1, Math.floor(sig.length / 300));
        return sig.filter((_, i) => i % step === 0).slice(0, 300)
          .map((v, i) => ({ t: +(i * step / 30).toFixed(2), bvp: +v.toFixed(4) }));
      })()
    : BVP_DATA;

  // POS gate values
  const rmHr = sr?.rhythmmamba_hr ?? M.rmHr;
  const posHr = sr?.pos_hr ?? M.posHr;
  const div   = sr?.divergence ?? M.divergence;
  const rel   = sr?.reliable ?? M.reliable;

  const BVPTip = ({ active, payload, label }) => {
    if (!active || !payload?.length) return null;
    return (
      <div style={{ background: C.surface, border: `1px solid ${C.borderStrong}`, borderRadius: 4, padding: '6px 10px', fontSize: 11, fontFamily: "'IBM Plex Mono', monospace" }}>
        <p style={{ color: C.muted }}>t = {label}s</p>
        <p style={{ color: C.accent }}>{payload[0]?.value?.toFixed(4)}</p>
      </div>
    );
  };

  const PSDTip = ({ active, payload }) => {
    if (!active || !payload?.length) return null;
    return (
      <div style={{ background: C.surface, border: `1px solid ${C.borderStrong}`, borderRadius: 4, padding: '6px 10px', fontSize: 11, fontFamily: "'IBM Plex Mono', monospace" }}>
        <p style={{ color: C.muted }}>{payload[0]?.payload?.freq?.toFixed(3)} Hz</p>
        <p style={{ color: C.accent }}>{payload[0]?.value?.toFixed(2)} μW/Hz</p>
      </div>
    );
  };

  const RadarTip = ({ active, payload }) => {
    if (!active || !payload?.length) return null;
    return (
      <div style={{ background: C.surface, border: `1px solid ${C.borderStrong}`, borderRadius: 4, padding: '6px 10px', fontSize: 11, fontFamily: "'IBM Plex Mono', monospace" }}>
        <p style={{ color: C.muted }}>{payload[0]?.payload?.metric}</p>
        <p style={{ color: C.accent }}>{payload[0]?.value}</p>
      </div>
    );
  };

  return (
    <div className="view-in" style={{ minHeight: '100vh', background: 'var(--bg)' }}>
      <Header dark={dark} onToggle={onToggle} current={V.CLINICAL} onNav={onNav} />
      <main style={{ maxWidth: 1200, margin: '0 auto', padding: '48px 24px' }}>
        <div style={{ marginBottom: 40 }}>
          <h1 style={{ fontFamily: "'DM Serif Display', serif", fontSize: 32, color: 'var(--text)', marginBottom: 6 }}>Clinical Report</h1>
          <p style={{ color: 'var(--muted)', fontSize: 14 }}>Full technical output from the rPPG signal processing pipeline</p>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(480px, 1fr))', gap: 28 }}>

          {/* LEFT */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 22 }}>
            {/* Metrics table */}
            <div style={{ background: 'var(--card)', border: '1px solid var(--border)', borderRadius: 4, padding: '26px 22px', boxShadow: 'var(--shadow)' }}>
              <SectionHead title="Signal Metrics" />
              <table style={{ width: '100%', borderCollapse: 'collapse' }}>
                <tbody>
                  {fullMetrics.map((m, i) => (
                    <tr key={i} style={{ borderBottom: '1px solid var(--border)' }}>
                      <td style={{ padding: '10px 0' }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: 13, color: 'var(--muted)' }}>
                          {m.label}<InfoTip content={m.tip} />
                        </div>
                      </td>
                      <td style={{ padding: '10px 0', textAlign: 'right' }}>
                        {isLoading ? (
                          <Skeleton height={16} width={80} />
                        ) : (
                          <>
                            <span style={{ fontFamily: "'IBM Plex Mono', monospace", fontSize: 14, fontWeight: 500, color: 'var(--text)' }}>{m.value}</span>
                            {m.unit && <span style={{ fontSize: 11, color: 'var(--muted)', marginLeft: 5 }}>{m.unit}</span>}
                          </>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* POS Quality Gate */}
            <div style={{ background: 'var(--card)', border: '1px solid var(--border)', borderRadius: 4, padding: '26px 22px', boxShadow: 'var(--shadow)' }}>
              <SectionHead title="POS Quality Gate" tip="Compares the RhythmMamba deep learning estimate with the classical POS algorithm (Wang et al. 2017). Divergence ≤ 10 BPM is considered reliable. Large divergence flags potential artefact or signal degradation." />
              <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
                <thead>
                  <tr style={{ borderBottom: '1px solid var(--bdst)' }}>
                    {['Metric', 'RhythmMamba', 'POS', 'Δ Divergence', 'Status'].map(h => (
                      <th key={h} style={{ padding: '5px 0', textAlign: 'left', fontSize: 10.5, color: 'var(--muted)', fontWeight: 600, letterSpacing: '0.05em', textTransform: 'uppercase' }}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td style={{ padding: '13px 0', color: 'var(--muted)', fontSize: 12 }}>Heart Rate</td>
                    <td style={{ padding: '13px 0', fontFamily: "'IBM Plex Mono', monospace", fontWeight: 500, color: 'var(--text)', fontSize: 13 }}>
                      {isLoading ? <Skeleton height={16} width={60} /> : `${typeof rmHr === 'number' ? rmHr.toFixed(1) : rmHr} bpm`}
                    </td>
                    <td style={{ padding: '13px 0', fontFamily: "'IBM Plex Mono', monospace", fontWeight: 500, color: 'var(--text)', fontSize: 13 }}>
                      {isLoading ? <Skeleton height={16} width={60} /> : (posHr != null ? `${typeof posHr === 'number' ? posHr.toFixed(1) : posHr} bpm` : '—')}
                    </td>
                    <td style={{ padding: '13px 0', fontFamily: "'IBM Plex Mono', monospace", color: C.safe, fontSize: 13 }}>
                      {isLoading ? <Skeleton height={16} width={50} /> : (div != null ? `${typeof div === 'number' ? div.toFixed(1) : div} bpm` : '—')}
                    </td>
                    <td style={{ padding: '13px 0' }}>
                      {isLoading ? <Skeleton height={20} width={60} /> : <Badge status={rel ? 'rel' : 'unrel'} />}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>

            {/* Model info */}
            <div style={{ background: 'var(--card)', border: '1px solid var(--border)', borderRadius: 4, padding: '22px 22px', boxShadow: 'var(--shadow)' }}>
              <SectionHead title="Model Information" />
              <div style={{ display: 'flex', flexDirection: 'column', gap: 9 }}>
                {[
                  ['Model',         'RhythmMamba (AAAI 2025)'],
                  ['Pretrained on', 'PURE Dataset'],
                  ['Weights',       'PURE_cross_RhythmMamba.pth'],
                  ['Architecture',  'Mamba SSM + rPPG Head'],
                  ['Input format',  '160 frames · 30 Hz · 128×128 px'],
                  ['Label type',    'Standardized BVP (z-score)'],
                  ['Validation',    'Tested on UBFC-rPPG (intra-dataset)'],
                ].map(([k, v]) => (
                  <div key={k} style={{ display: 'flex', justifyContent: 'space-between', gap: 16, alignItems: 'baseline' }}>
                    <span style={{ fontSize: 12, color: 'var(--muted)', flexShrink: 0 }}>{k}</span>
                    <span style={{ fontFamily: "'IBM Plex Mono', monospace", fontSize: 11.5, color: 'var(--text)', textAlign: 'right' }}>{v}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* RIGHT */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 22 }}>
            {/* BVP Waveform */}
            <div style={{ background: 'var(--card)', border: '1px solid var(--border)', borderRadius: 4, padding: '26px 22px', boxShadow: 'var(--shadow)' }}>
              <SectionHead title="BVP Waveform" tip="Blood Volume Pulse signal predicted by RhythmMamba. Z-score normalised output, bandpass filtered 0.75–2.5 Hz. Fundamental frequency ≈1.45 Hz corresponds to 87 BPM." />
              {isLoading ? (
                <Skeleton height={175} />
              ) : (
                <ResponsiveContainer width="100%" height={175}>
                  <LineChart data={bvpData} margin={{ top: 4, right: 8, left: -22, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke={C.border} />
                    <XAxis dataKey="t" tickFormatter={v => `${v}s`} interval={59} tick={{ fontSize: 10, fill: C.muted, fontFamily: "'IBM Plex Mono', monospace" }} />
                    <YAxis tick={{ fontSize: 10, fill: C.muted, fontFamily: "'IBM Plex Mono', monospace" }} />
                    <RechartTooltip content={<BVPTip />} />
                    <Line type="monotone" dataKey="bvp" stroke={C.accent} dot={false} strokeWidth={1.6} />
                  </LineChart>
                </ResponsiveContainer>
              )}
            </div>

            {/* HRV Radar */}
            <div style={{ background: 'var(--card)', border: '1px solid var(--border)', borderRadius: 4, padding: '26px 22px', boxShadow: 'var(--shadow)' }}>
              <SectionHead title="HRV Profile" tip="Radar chart of normalised HRV metrics (0–100 scale). HR and Resp normalised to max expected physiological values. RMSSD, SDNN, pNN50 shown on matching scale." />
              {isLoading ? (
                <Skeleton height={215} />
              ) : (
                <ResponsiveContainer width="100%" height={215}>
                  <RadarChart data={RADAR_DATA} margin={{ top: 8, right: 28, left: 28, bottom: 8 }}>
                    <PolarGrid stroke={C.borderStrong} />
                    <PolarAngleAxis dataKey="metric" tick={{ fontSize: 12, fill: C.muted, fontFamily: "'IBM Plex Sans', sans-serif" }} />
                    <PolarRadiusAxis domain={[0, 100]} tick={false} axisLine={false} />
                    <Radar dataKey="value" stroke={C.accent} fill={C.accent} fillOpacity={0.16} strokeWidth={2} />
                    <RechartTooltip content={<RadarTip />} />
                  </RadarChart>
                </ResponsiveContainer>
              )}
            </div>

            {/* PSD */}
            <div style={{ background: 'var(--card)', border: '1px solid var(--border)', borderRadius: 4, padding: '26px 22px', boxShadow: 'var(--shadow)' }}>
              <SectionHead title="Frequency Spectrum (PSD)" tip="Power Spectral Density of the BVP signal via FFT periodogram. Shaded region (0.75–2.5 Hz) is the HR frequency band. Peak at 1.45 Hz corresponds to 87 BPM." />
              {isLoading ? (
                <Skeleton height={175} />
              ) : (
                <ResponsiveContainer width="100%" height={175}>
                  <AreaChart data={PSD_DATA} margin={{ top: 4, right: 8, left: -22, bottom: 0 }}>
                    <defs>
                      <linearGradient id="psdGrd" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%"  stopColor={C.accent} stopOpacity={0.28} />
                        <stop offset="95%" stopColor={C.accent} stopOpacity={0.02} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke={C.border} />
                    <XAxis dataKey="freq" type="number" domain={[0, 3]} tickFormatter={v => `${v}Hz`} interval={24} tick={{ fontSize: 10, fill: C.muted, fontFamily: "'IBM Plex Mono', monospace" }} />
                    <YAxis tick={{ fontSize: 10, fill: C.muted, fontFamily: "'IBM Plex Mono', monospace" }} />
                    <RechartTooltip content={<PSDTip />} />
                    <ReferenceArea x1={0.75} x2={2.5} fill={C.accent} fillOpacity={0.09} stroke={C.accent} strokeOpacity={0.35} strokeDasharray="4 4" />
                    <Area type="monotone" dataKey="power" stroke={C.accent} fill="url(#psdGrd)" strokeWidth={1.6} dot={false} />
                  </AreaChart>
                </ResponsiveContainer>
              )}
              <div style={{ display: 'flex', alignItems: 'center', gap: 7, marginTop: 10, fontSize: 11, color: C.muted }}>
                <div style={{ width: 14, height: 8, background: C.accent, opacity: 0.28, borderRadius: 1 }} />
                HR band (0.75–2.5 Hz)
              </div>
            </div>
          </div>
        </div>

        <div style={{ marginTop: 40, paddingTop: 28, borderTop: '1px solid var(--border)' }}>
          <button
            onClick={() => onNav(V.PATIENT)}
            style={{
              display: 'flex', alignItems: 'center', gap: 7,
              background: 'var(--surface)', border: '1px solid var(--bdst)', borderRadius: 4,
              padding: '9px 16px', fontSize: 13, color: 'var(--muted)',
              cursor: 'pointer', fontFamily: "'IBM Plex Sans', sans-serif",
            }}
          >
            ← Patient View
          </button>
        </div>
      </main>
    </div>
  );
};

// ─── App ──────────────────────────────────────────────────────────────────────

export default function App() {
  const [view, setView]           = useState(V.LANDING);
  const [dark, setDark]           = useState(false);
  const [scanResult, setScanResult] = useState(null);
  const [scanError, setScanError]   = useState(null);
  const [isLoading, setIsLoading]   = useState(false);

  useEffect(() => { injectStyles(dark); }, [dark]);

  const nav    = (v) => setView(v);
  const toggle = ()  => setDark((d) => !d);

  const sharedProps = { dark, onToggle: toggle, onNav: nav };

  const render = () => {
    switch (view) {
      case V.SCAN:
        return (
          <ScanView
            key={V.SCAN}
            {...sharedProps}
            scanError={scanError}
            setScanResult={setScanResult}
            setIsLoading={setIsLoading}
            setScanError={setScanError}
          />
        );
      case V.PATIENT:
        return (
          <PatientView
            key={V.PATIENT}
            {...sharedProps}
            isLoading={isLoading}
            scanResult={scanResult}
          />
        );
      case V.CLINICAL:
        return (
          <ClinicalView
            key={V.CLINICAL}
            {...sharedProps}
            isLoading={isLoading}
            scanResult={scanResult}
          />
        );
      default:
        return <LandingView key={V.LANDING} {...sharedProps} />;
    }
  };

  return (
    <div style={{ minHeight: '100vh', background: 'var(--bg)', color: 'var(--text)' }}>
      <TopLoader isLoading={isLoading} />
      {render()}
    </div>
  );
}

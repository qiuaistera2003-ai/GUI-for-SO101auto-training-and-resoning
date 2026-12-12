import React, { useEffect, useRef } from "react";
import type { Telemetry } from "@/lib/platformApi";

/**
 * 一个关节最近几秒的曲线：主臂（蓝）、下发目标（灰虚线）、从臂实测（白）。
 * 用 canvas 自己画，不用图表库：30 Hz 刷新时 React 图表库太重。
 */
const TrackingChart: React.FC<{
  history: React.MutableRefObject<Telemetry[]>;
  joint: string;
  seconds?: number;
}> = ({ history, joint, seconds = 6 }) => {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    let raf = 0;
    const draw = () => {
      raf = requestAnimationFrame(draw);
      const c = ref.current;
      if (!c) return;
      const dpr = window.devicePixelRatio || 1;
      const w = c.clientWidth;
      const h = c.clientHeight;
      if (c.width !== w * dpr || c.height !== h * dpr) {
        c.width = w * dpr;
        c.height = h * dpr;
      }
      const g = c.getContext("2d");
      if (!g) return;
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.clearRect(0, 0, w, h);
      const hist = history.current;
      if (hist.length < 2) return;
      const tEnd = hist[hist.length - 1].t;
      const pts = hist.filter((x) => x.t > tEnd - seconds);
      const series: [
        string,
        (x: Telemetry) => number | undefined,
        number[] | null,
      ][] = [
        ["#38bdf8", (x) => x.leader?.[joint], null],
        ["#9ca3af", (x) => x.target?.[joint], [4, 3]],
        ["#ffffff", (x) => x.follower?.[joint], null],
      ];
      let lo = Infinity;
      let hi = -Infinity;
      for (const p of pts)
        for (const [, f] of series) {
          const v = f(p);
          if (v !== undefined) {
            lo = Math.min(lo, v);
            hi = Math.max(hi, v);
          }
        }
      if (!isFinite(lo)) return;
      const pad = Math.max(2, (hi - lo) * 0.1);
      lo -= pad;
      hi += pad;
      const X = (t: number) => ((t - (tEnd - seconds)) / seconds) * w;
      const Y = (v: number) => h - ((v - lo) / (hi - lo)) * h;
      g.strokeStyle = "#1f2937";
      g.lineWidth = 1;
      g.beginPath();
      g.moveTo(0, h / 2);
      g.lineTo(w, h / 2);
      g.stroke();
      for (const [color, f, dash] of series) {
        g.strokeStyle = color;
        g.setLineDash(dash ?? []);
        g.lineWidth = 1.5;
        g.beginPath();
        let started = false;
        for (const p of pts) {
          const v = f(p);
          if (v === undefined) {
            started = false;
            continue;
          }
          if (!started) g.moveTo(X(p.t), Y(v));
          else g.lineTo(X(p.t), Y(v));
          started = true;
        }
        g.stroke();
      }
      g.setLineDash([]);
      g.fillStyle = "#9ca3af";
      g.font = "10px sans-serif";
      g.fillText(`${hi.toFixed(0)}`, 2, 10);
      g.fillText(`${lo.toFixed(0)}`, 2, h - 2);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [history, joint, seconds]);

  return <canvas ref={ref} className="w-full h-full block" />;
};

export default TrackingChart;

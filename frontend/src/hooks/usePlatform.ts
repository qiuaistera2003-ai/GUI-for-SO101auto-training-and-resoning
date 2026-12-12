import { useEffect, useRef, useState } from "react";
import { useApi } from "@/contexts/ApiContext";
import type {
  PlatformEvent,
  PlatformStatus,
  Telemetry,
} from "@/lib/platformApi";

/**
 * 订阅 /ws/platform。
 *
 * role="operator"：这个页面算"有人在看"。服务器每约 33 ms 发 ping，这里收到立刻回 pong；
 * 页面关掉、断网或标签页被浏览器冻结时 pong 停止，服务器 0.5 s 后让机械臂暂停并保持。
 * role="viewer"：只看不算数（例如全局急停按钮只用它看状态）。
 */
export function usePlatform(role: "operator" | "viewer" = "viewer") {
  const { wsBaseUrl } = useApi();
  const [connected, setConnected] = useState(false);
  const [status, setStatus] = useState<PlatformStatus | null>(null);
  const [telemetry, setTelemetry] = useState<Telemetry | null>(null);
  const [events, setEvents] = useState<PlatformEvent[]>([]);
  const history = useRef<Telemetry[]>([]);

  useEffect(() => {
    let ws: WebSocket | null = null;
    let closed = false;
    let retry: ReturnType<typeof setTimeout> | null = null;
    let delay = 500;

    const connect = () => {
      if (closed) return;
      ws = new WebSocket(`${wsBaseUrl}/ws/platform?role=${role}`);
      ws.onopen = () => {
        setConnected(true);
        delay = 500;
      };
      ws.onmessage = (ev) => {
        let msg: { type: string; [k: string]: unknown };
        try {
          msg = JSON.parse(ev.data);
        } catch {
          return;
        }
        switch (msg.type) {
          case "ping":
            // 先回 pong 再做别的，回得越快越不容易误触发看门狗
            ws?.send(JSON.stringify({ type: "pong", seq: msg.seq }));
            break;
          case "status":
            setStatus(msg.status as PlatformStatus);
            break;
          case "telemetry": {
            const t = msg.telemetry as Telemetry;
            history.current.push(t);
            if (history.current.length > 300) history.current.splice(0, 100);
            setTelemetry(t);
            break;
          }
          case "event":
            setEvents((prev) => {
              const next = [...prev, msg.event as PlatformEvent];
              return next.length > 200 ? next.slice(-200) : next;
            });
            break;
        }
      };
      ws.onclose = () => {
        setConnected(false);
        if (closed) return;
        retry = setTimeout(connect, delay);
        delay = Math.min(delay * 2, 5000);
      };
      ws.onerror = () => setConnected(false);
    };

    connect();
    return () => {
      closed = true;
      if (retry) clearTimeout(retry);
      ws?.close(1000);
    };
  }, [wsBaseUrl, role]);

  return { connected, status, telemetry, events, history };
}

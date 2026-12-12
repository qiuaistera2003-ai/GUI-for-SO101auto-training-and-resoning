import React from "react";
import { cn } from "@/lib/utils";
import { MOTORS, MOTOR_LABELS, type Telemetry } from "@/lib/platformApi";

const fmt = (v: number | undefined | null) =>
  v === undefined || v === null ? "—" : v.toFixed(1);

const TelemetryTable: React.FC<{ t: Telemetry | null }> = ({ t }) => {
  return (
    <table
      className="w-full text-xs tabular-nums"
      data-testid="telemetry-table"
    >
      <thead className="text-gray-400">
        <tr>
          <th className="text-left font-normal py-1">关节</th>
          <th className="text-right font-normal">从臂实测</th>
          <th className="text-right font-normal">主臂</th>
          <th className="text-right font-normal">下发目标</th>
          <th className="text-right font-normal">跟踪误差</th>
        </tr>
      </thead>
      <tbody>
        {MOTORS.map((m) => {
          const step = t?.guard.step.includes(m);
          const limit = t?.guard.limit.includes(m);
          const err = t?.tracking_error?.[m];
          return (
            <tr key={m} className="border-t border-gray-800">
              <td className="py-1 text-gray-300">
                {MOTOR_LABELS[m]}
                {limit && (
                  <span className="ml-1 text-orange-400" title="被关节限位夹住">
                    限位
                  </span>
                )}
                {step && (
                  <span className="ml-1 text-yellow-400" title="被每帧限速摊开">
                    限速
                  </span>
                )}
              </td>
              <td className="text-right text-white">{fmt(t?.follower?.[m])}</td>
              <td className="text-right text-sky-300">{fmt(t?.leader?.[m])}</td>
              <td className="text-right text-gray-300">
                {fmt(t?.target?.[m])}
              </td>
              <td
                className={cn(
                  "text-right",
                  err !== undefined && Math.abs(err) > 5
                    ? "text-orange-400"
                    : "text-gray-400",
                )}
              >
                {fmt(err)}
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
};

export default TelemetryTable;

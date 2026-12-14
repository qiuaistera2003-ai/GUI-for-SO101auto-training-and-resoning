import React from "react";
import HfAuthChip from "./HfAuthChip";
import TourLauncher from "@/components/onboarding/TourLauncher";
import { Link } from "react-router-dom";
import { Cpu, Gauge, Hand, Map as MapIcon } from "lucide-react";

const LandingTopBar: React.FC = () => {
  return (
    <header className="sticky top-0 z-30 w-full border-b border-gray-800 bg-black/95 backdrop-blur supports-[backdrop-filter]:bg-black/70">
      <div className="mx-auto flex h-12 max-w-7xl items-center justify-between px-4">
        <div className="flex items-center gap-2">
          <img
            src="/lovable-uploads/5e648747-34b7-4d8f-93fd-4dbd00aeeefc.png"
            alt="LeLab"
            className="h-7 w-7"
          />
          <span className="text-base font-semibold tracking-tight text-white">
            LeLab
          </span>
        </div>
        <div className="flex items-center gap-2">
          <Link
            to="/console"
            className="flex items-center gap-1 rounded-md bg-blue-600 px-3 py-1 text-sm font-medium text-white hover:bg-blue-500"
            data-testid="console-link"
          >
            <Gauge className="h-4 w-4" /> 控制台
          </Link>
          <Link
            to="/inference-center"
            className="flex items-center gap-1 rounded-md bg-emerald-700 px-3 py-1 text-sm font-medium text-white hover:bg-emerald-600"
            data-testid="inference-center-link"
          >
            <Cpu className="h-4 w-4" /> 推理中心
          </Link>
          <Link
            to="/hil"
            className="flex items-center gap-1 rounded-md bg-red-700 px-3 py-1 text-sm font-medium text-white hover:bg-red-600"
            data-testid="hil-link"
          >
            <Hand className="h-4 w-4" /> 接管续训
          </Link>
          <Link
            to="/genmap"
            className="flex items-center gap-1 rounded-md bg-indigo-700 px-3 py-1 text-sm font-medium text-white hover:bg-indigo-600"
            data-testid="genmap-link"
          >
            <MapIcon className="h-4 w-4" /> 泛化热力图
          </Link>
          <TourLauncher variant="inline" />
          <HfAuthChip />
        </div>
      </div>
    </header>
  );
};

export default LandingTopBar;

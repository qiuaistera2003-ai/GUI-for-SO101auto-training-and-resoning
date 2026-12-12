import React from "react";
import { useLocation } from "react-router-dom";
import EstopButton from "./EstopButton";

/** 除控制台页面（顶栏已有大急停按钮）外，每个页面左下角一个急停按钮。 */
const GlobalEstop: React.FC = () => {
  const { pathname } = useLocation();
  if (pathname.startsWith("/console")) return null;
  return <EstopButton size="fab" />;
};

export default GlobalEstop;

import { BrowserRouter, Routes, Route } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ThemeProvider } from "@/contexts/ThemeContext";
import { UrdfProvider } from "@/contexts/UrdfContext";
import { DragAndDropProvider } from "@/contexts/DragAndDropContext";
import { Toaster } from "@/components/ui/toaster";
import Landing from "@/pages/Landing";
import Teleoperation from "@/pages/Teleoperation";
import Calibration from "@/pages/Calibration";
import Recording from "@/pages/Recording";
import Training from "@/pages/Training";
import Inference from "@/pages/Inference";
import EditDataset from "@/pages/EditDataset";
import Upload from "@/pages/Upload";
import Console from "@/pages/Console";
import InferenceCenter from "@/pages/InferenceCenter";
import HilLoop from "@/pages/HilLoop";
import GenMap from "@/pages/GenMap";
import GlobalEstop from "@/components/platform/GlobalEstop";
import LoopNavigator from "@/components/guide/LoopNavigator";

import NotFound from "@/pages/NotFound";
import SingleTabGuard from "@/components/SingleTabGuard";
import TeleopStopNotice from "@/components/TeleopStopNotice";
import UpdateNotice from "@/components/UpdateNotice";
import { TooltipProvider } from "@radix-ui/react-tooltip";
import { ApiProvider } from "./contexts/ApiContext";
import { HfAuthProvider } from "./contexts/HfAuthContext";
import { OnboardingProvider } from "./contexts/OnboardingContext";

const queryClient = new QueryClient();

function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <TooltipProvider>
        <ThemeProvider>
          <ApiProvider>
            <HfAuthProvider>
              <UrdfProvider>
                <DragAndDropProvider>
                  <BrowserRouter>
                    <SingleTabGuard>
                      <OnboardingProvider>
                        <TeleopStopNotice />
                        <UpdateNotice />
                        <Routes>
                          <Route path="/" element={<Landing />} />
                          <Route path="/teleoperation" element={<Teleoperation />} />
                          <Route path="/recording" element={<Recording />} />
                          <Route path="/upload" element={<Upload />} />
                          <Route path="/training" element={<Training />} />
                          <Route path="/training/:jobId" element={<Training />} />
                          <Route path="/inference" element={<Inference />} />
                          <Route path="/calibration" element={<Calibration />} />
                          <Route path="/edit-dataset" element={<EditDataset />} />
                          <Route path="/console" element={<Console />} />
                          <Route path="/inference-center" element={<InferenceCenter />} />
                          <Route path="/hil" element={<HilLoop />} />
                          <Route path="/genmap" element={<GenMap />} />

                          <Route path="*" element={<NotFound />} />
                        </Routes>
                      </OnboardingProvider>
                    </SingleTabGuard>
                    <GlobalEstop />
                    <LoopNavigator />
                    <Toaster />
                  </BrowserRouter>
                </DragAndDropProvider>
              </UrdfProvider>
            </HfAuthProvider>
          </ApiProvider>
        </ThemeProvider>
      </TooltipProvider>
    </QueryClientProvider>
  );
}

export default App;

import { Routes, Route, Link, Navigate, useLocation } from "react-router-dom";
import { LeaderboardPage } from "@/pages/LeaderboardPage";
import { ViewerPage } from "@/pages/ViewerPage";
import { AdminPage } from "@/pages/AdminPage";
import { ThemeToggle } from "@/components/ThemeToggle";

const IS_STATIC_MODE = import.meta.env.VITE_STATIC_MODE === "true";

export function App() {
  const { pathname } = useLocation();
  const isViewer = pathname.startsWith("/results/");

  return (
    <div className="min-h-screen flex flex-col">
      {!isViewer && (
        <header className="border-b border-border bg-card px-6 py-3 flex items-center justify-between">
          <Link to="/" className="text-lg font-bold tracking-tight">
            RuQualBench
          </Link>
          <ThemeToggle />
        </header>
      )}
      <main className="flex-1">
        <Routes>
          <Route path="/" element={<LeaderboardPage />} />
          <Route path="/results/:modelId" element={<ViewerPage />} />
          {!IS_STATIC_MODE && <Route path="/admin" element={<AdminPage />} />}
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
    </div>
  );
}

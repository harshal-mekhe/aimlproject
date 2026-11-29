import React, { useState, useEffect, useCallback, lazy, Suspense } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource-variable/dm-sans/wght.css";
import "@fontsource-variable/manrope/wght.css";
import "./style.css";
import { Workspace } from "./lib/workspace";
import { currentPage } from "./lib/nav";
import { Navbar, Sidebar } from "./components/Navigation";
import { Home } from "./pages/Home";
const DatasetPage = lazy(() =>
  import("./pages/Dataset").then((m) => ({ default: m.DatasetPage })),
);
const ModelPage = lazy(() =>
  import("./pages/Model").then((m) => ({ default: m.ModelPage })),
);
const PredictionPage = lazy(() =>
  import("./pages/Prediction").then((m) => ({ default: m.PredictionPage })),
);
const OutlookPage = lazy(() =>
  import("./pages/MonthlyExplorer").then((m) => ({ default: m.MonthlyExplorer })),
);
function App() {
  const [page, setPage] = useState(currentPage),
    [drawer, setDrawer] = useState(false),
    [theme, setTheme] = useState(() =>
      localStorage.getItem("aquasense-theme") === "dark" ? "dark" : "light",
    );
  const close = useCallback(() => setDrawer(false), []);
  useEffect(() => {
    const change = () => {
      setPage(currentPage());
      setDrawer(false);
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", change);
    return () => window.removeEventListener("hashchange", change);
  }, []);
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("aquasense-theme", theme);
  }, [theme]);
  return (
    <Workspace>
      <a
        href="#main-content"
        className="skip-link"
        onClick={(e) => {
          e.preventDefault();
          document.getElementById("main-content")?.focus();
        }}
      >
        Skip to content
      </a>
      <Sidebar page={page} open={drawer} close={close} />
      <div className="main-shell">
        <Navbar
          page={page}
          toggle={() => setDrawer(!drawer)}
          theme={theme}
          switchTheme={() => setTheme(theme === "dark" ? "light" : "dark")}
        />
        <main id="main-content" tabIndex={-1} key={page}>
          <Suspense fallback={<p role="status">Loading workspace…</p>}>
            {page === "overview" ? (
              <Home />
            ) : page === "dataset" ? (
              <DatasetPage />
            ) : page === "prediction" ? (
              <PredictionPage />
            ) : page === "outlook" ? (
              <OutlookPage />
            ) : (
              <ModelPage kind={page} />
            )}
          </Suspense>
        </main>
      </div>
    </Workspace>
  );
}
createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);

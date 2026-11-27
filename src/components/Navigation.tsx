import { useEffect, useRef } from "react";
import {
  ChevronRight,
  PanelLeft,
  GraduationCap,
  Sun,
  Moon,
  MapPin,
  Radio,
  Menu,
  X,
  CloudRain,
  BookOpen,
} from "lucide-react";
import { useWorkspace } from "../lib/workspace";
import { links } from "../lib/nav";
import type { Page } from "../lib/types";
export function Sidebar({
  page,
  open,
  close,
}: {
  page: Page;
  open: boolean;
  close: () => void;
}) {
  const { data } = useWorkspace();
  const drawer = useRef<HTMLElement>(null);
  useEffect(() => {
    if (!open) return;
    const origin = document.activeElement as HTMLElement;
    drawer.current?.querySelector<HTMLButtonElement>("button")?.focus();
    const handle = (e: KeyboardEvent) => {
      if (e.key === "Escape") close();
      if (e.key === "Tab") {
        const l = drawer.current?.querySelectorAll<HTMLElement>("a,button");
        if (!l?.length) return;
        if (e.shiftKey && document.activeElement === l[0]) {
          e.preventDefault();
          l[l.length - 1].focus();
        } else if (!e.shiftKey && document.activeElement === l[l.length - 1]) {
          e.preventDefault();
          l[0].focus();
        }
      }
    };
    document.addEventListener("keydown", handle);
    return () => {
      document.removeEventListener("keydown", handle);
      origin?.focus();
    };
  }, [open, close]);
  return (
    <>
      {open && (
        <button
          className="scrim"
          onClick={close}
          aria-label="Close navigation"
        />
      )}
      <aside
        ref={drawer}
        className={"sidebar " + (open ? "shown" : "")}
        aria-label="Primary navigation"
      >
        <div className="brand-row">
          <a className="brand" href="#overview" onClick={close}>
            <span className="brand-icon">
              <CloudRain size={26} />
            </span>
            <span>
              AquaSense <b>AI</b>
            </span>
          </a>
          <button
            className="drawer-close icon-button"
            onClick={close}
            aria-label="Close navigation"
          >
            <X />
          </button>
        </div>
        <nav>
          {["Workspace", "Machine learning", "Prediction"].map((g) => (
            <div className="nav-group" key={g}>
              <div className="nav-label">{g}</div>
              {links
                .filter((l) => l.group === g)
                .map((l) => (
                  <a
                    key={l.id}
                    href={"#" + l.id}
                    onClick={close}
                    aria-current={page === l.id ? "page" : undefined}
                    className={"nav-link " + (page === l.id ? "selected" : "")}
                  >
                    <l.icon size={19} strokeWidth={1.8} />
                    {l.name}
                  </a>
                ))}
            </div>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="connection">
            <span>
              <Radio size={16} /> Connection status
            </span>
            <small>
              <i className={"dot " + (data ? "green" : "amber")} />
              {data ? "Dataset connected" : "Dataset not connected"}
            </small>
          </div>
          <div className="academic">
            <span className="academic-icon">
              <GraduationCap size={21} />
            </span>
            <div>
              <b>Academic workspace</b>
              <small>AIML major project</small>
            </div>
          </div>
        </div>
      </aside>
    </>
  );
}
export function Navbar({
  page,
  toggle,
  theme,
  switchTheme,
}: {
  page: Page;
  toggle: () => void;
  theme: string;
  switchTheme: () => void;
}) {
  return (
    <header className="navbar">
      <div className="crumb">
        <button
          className="mobile-toggle icon-button"
          onClick={toggle}
          aria-label="Open navigation"
        >
          <Menu size={21} />
        </button>
        <PanelLeft size={16} className="desktop-only" />
        <span className="desktop-only">Workspace</span>
        <ChevronRight size={13} className="desktop-only" />
        <strong>{links.find((l) => l.id === page)?.name}</strong>
      </div>
      <div className="navbar-right">
        <span className="academic-tag">
          <BookOpen size={14} /> Academic project
        </span>
        <span className="navbar-rule" />
        <button
          className="icon-button"
          onClick={switchTheme}
          aria-label={theme === "dark" ? "Use light theme" : "Use dark theme"}
        >
          {theme === "dark" ? <Moon size={18} /> : <Sun size={18} />}
        </button>
      </div>
    </header>
  );
}
export function Region() {
  return (
    <span className="region">
      <MapPin size={15} /> Maharashtra, India
    </span>
  );
}

import { useEffect, useRef, type ReactNode, type CSSProperties } from "react";
import { Database, Unplug, X, type LucideIcon } from "lucide-react";
export const accentStyle = (accent: string) =>
  ({ "--accent": accent }) as CSSProperties;
export function IconBox({
  icon: Icon,
  color = "blue",
  small = false,
}: {
  icon: LucideIcon;
  color?: string;
  small?: boolean;
}) {
  return (
    <span className={"icon-box " + color + (small ? " small" : "")}>
      <Icon size={small ? 17 : 22} strokeWidth={1.8} />
    </span>
  );
}
export function DatasetStatCard({
  icon,
  color,
  value,
  label,
  note,
}: {
  icon: LucideIcon;
  color: string;
  value: string;
  label: string;
  note?: string;
}) {
  return (
    <div className="stat-card">
      <div className="stat-head">
        <IconBox icon={icon} color={color} />
        <span>{label}</span>
      </div>
      <strong>{value}</strong>
      {note && <small>{note}</small>}
    </div>
  );
}
export function PageTitle({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: ReactNode;
}) {
  return (
    <div className="page-title">
      <div>
        <h1>{title}</h1>
        <p>{description}</p>
      </div>
      {action}
    </div>
  );
}
export function Empty({
  title = "Dataset not connected",
  children,
  icon: Icon = Database,
}: {
  title?: string;
  children: ReactNode;
  icon?: LucideIcon;
}) {
  return (
    <div className="empty">
      <IconBox icon={Icon} color="slate" />
      <strong>{title}</strong>
      <p>{children}</p>
    </div>
  );
}
export function Notice({ children }: { children: ReactNode }) {
  return (
    <div className="notice">
      <Unplug size={16} />
      <span>{children}</span>
    </div>
  );
}
export function Modal({
  title,
  onClose,
  children,
}: {
  title: string;
  onClose: () => void;
  children: ReactNode;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const el = ref.current,
      previous = document.activeElement as HTMLElement;
    el?.showModal();
    return () => {
      el?.close();
      previous?.focus();
    };
  }, []);
  return (
    <dialog
      ref={ref}
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onClick={(e) => {
        if (e.target === ref.current) onClose();
      }}
    >
      <div className="modal-body">
        <div className="section-heading">
          <h2>{title}</h2>
          <button
            className="icon-button"
            aria-label="Close dialog"
            onClick={onClose}
          >
            <X size={19} />
          </button>
        </div>
        {children}
      </div>
    </dialog>
  );
}
export function Tabs({
  items,
  active,
  onChange,
}: {
  items: string[];
  active: string;
  onChange: (s: string) => void;
}) {
  return (
    <nav className="tabs" aria-label="Page views">
      {items.map((t) => (
        <button key={t} aria-pressed={active === t} onClick={() => onChange(t)}>
          {t}
        </button>
      ))}
    </nav>
  );
}
export function Panel({
  title,
  children,
  extra,
}: {
  title: string;
  children: ReactNode;
  extra?: ReactNode;
}) {
  return (
    <section className="panel">
      <div className="section-heading">
        <h2>{title}</h2>
        {extra}
      </div>
      {children}
    </section>
  );
}

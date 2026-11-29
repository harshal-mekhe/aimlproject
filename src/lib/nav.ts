import {
  LayoutDashboard,
  Database,
  ChartNoAxesCombined,
  Waypoints,
  Layers3,
  ScatterChart,
  CloudRain,
  CalendarRange,
} from "lucide-react";
import type { Page } from "./types";
export const links = [
  {
    id: "overview",
    name: "Project Overview",
    icon: LayoutDashboard,
    group: "Workspace",
  },
  {
    id: "dataset",
    name: "Dataset Explorer",
    icon: Database,
    group: "Workspace",
  },
  {
    id: "regression",
    name: "Regression",
    icon: ChartNoAxesCombined,
    group: "Machine learning",
  },
  {
    id: "classification",
    name: "Classification",
    icon: Waypoints,
    group: "Machine learning",
  },
  {
    id: "ensemble",
    name: "Ensemble Learning",
    icon: Layers3,
    group: "Machine learning",
  },
  {
    id: "clustering",
    name: "Clustering",
    icon: ScatterChart,
    group: "Machine learning",
  },
  {
    id: "prediction",
    name: "Rainfall Prediction",
    icon: CloudRain,
    group: "Prediction",
  },
  {
    id: "outlook",
    name: "Monthly Model Explorer",
    icon: CalendarRange,
    group: "Prediction",
  },
] as const;
export function currentPage(): Page {
  const id = location.hash.slice(1);
  return links.find((l) => l.id === id)?.id ?? "overview";
}

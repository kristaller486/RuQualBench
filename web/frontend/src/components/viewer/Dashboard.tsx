import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  Legend,
} from "recharts";
import type { LeaderboardEntry, ModelResults, VariantSummary } from "@/types";
import {
  ERROR_TYPE_LABELS,
  ERROR_TYPE_COLORS,
  formatWithSE,
} from "@/lib/utils";

interface Props {
  data: ModelResults;
  summary?: VariantSummary | LeaderboardEntry;
}

const TOOLTIP_CONTENT_STYLE = {
  backgroundColor: "var(--color-card)",
  borderColor: "var(--color-border)",
  borderRadius: "8px",
  color: "var(--color-foreground)",
  fontSize: "12px",
  boxShadow: "0 4px 12px rgb(0 0 0 / 0.15)",
};

const TOOLTIP_ITEM_STYLE = {
  color: "var(--color-foreground)",
};

function MetricCard({
  label,
  value,
  color,
}: {
  label: string;
  value: string;
  color?: string;
}) {
  return (
    <div className="bg-card border border-border rounded-lg px-4 py-3">
      <div className="text-xs text-muted-foreground mb-1">{label}</div>
      <div className="text-xl font-bold font-mono" style={{ color }}>
        {value}
      </div>
    </div>
  );
}

export function Dashboard({ data, summary }: Props) {
  const agg = summary ?? data.aggregated;

  const errorTypeData = Object.entries(agg.error_types)
    .filter(([, v]) => v > 0)
    .map(([type, count]) => ({
      name: ERROR_TYPE_LABELS[type] || type,
      value: count,
      color: ERROR_TYPE_COLORS[type] || "#6b7280",
    }))
    .sort((a, b) => b.value - a.value);

  const totalErrors = errorTypeData.reduce((acc, item) => acc + item.value, 0);

  const barData = Object.entries(agg.error_types_by_level)
    .filter(([type]) => {
      const levels = agg.error_types_by_level[type];
      return levels["1"] + levels["2"] + levels["3"] > 0;
    })
    .map(([type]) => ({
      name: ERROR_TYPE_LABELS[type] || type,
      L3: agg.error_types_by_level[type]["3"],
      L2: agg.error_types_by_level[type]["2"],
      L1: agg.error_types_by_level[type]["1"],
    }))
    .sort(
      (a, b) =>
        b["L3"] * 2 + b["L2"] + b["L1"] * 0.5 - (a["L3"] * 2 + a["L2"] + a["L1"] * 0.5)
    );

  const barChartHeight = Math.max(260, barData.length * 32 + 44);

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-3">
        <MetricCard
          label="L3 (критичные) / 1K"
          value={formatWithSE(agg.l3_per_1k, agg.l3_per_1k_se)}
          color="#ef4444"
        />
        <MetricCard
          label="L2 (обычные) / 1K"
          value={formatWithSE(agg.l2_per_1k, agg.l2_per_1k_se)}
          color="#f59e0b"
        />
        <MetricCard
          label="L1 (незначит.) / 1K"
          value={formatWithSE(agg.l1_per_1k, agg.l1_per_1k_se)}
          color="#eab308"
        />
        <MetricCard
          label="Взвешенное / 1K"
          value={formatWithSE(agg.weighted_per_1k, agg.weighted_per_1k_se)}
        />
        <MetricCard
          label="Взвешенное / ответ"
          value={formatWithSE(agg.weighted_per_avg, agg.weighted_per_avg_se)}
        />
        <MetricCard
          label="Ср. длина ответа"
          value={`${agg.avg_tokens} tok`}
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-card border border-border rounded-lg p-4">
          <h3 className="text-sm font-medium mb-3">Распределение типов ошибок</h3>
          <div className="flex flex-col sm:flex-row items-center gap-6">
            <div className="w-[196px] h-[196px] shrink-0 overflow-hidden">
              <ResponsiveContainer width={196} height={196}>
                <PieChart>
                  <Pie
                    data={errorTypeData}
                    dataKey="value"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    outerRadius={82}
                    innerRadius={44}
                    paddingAngle={2}
                    stroke="var(--color-card)"
                    strokeWidth={2}
                  >
                    {errorTypeData.map((entry, i) => (
                      <Cell key={i} fill={entry.color} />
                    ))}
                  </Pie>
                  <Tooltip
                    contentStyle={TOOLTIP_CONTENT_STYLE}
                    itemStyle={TOOLTIP_ITEM_STYLE}
                    formatter={(val: any, name: any) => {
                      const num = Number(val) || 0;
                      const pct = totalErrors > 0 ? ((num / totalErrors) * 100).toFixed(1) : "0";
                      return [`${num} (${pct}%)`, name];
                    }}
                  />
                </PieChart>
              </ResponsiveContainer>
            </div>
            <div className="flex-1 w-full space-y-1.5 text-xs">
              {errorTypeData.map((item) => {
                const pct = totalErrors > 0 ? (item.value / totalErrors) * 100 : 0;
                return (
                  <div
                    key={item.name}
                    className="flex items-center justify-between gap-2 py-0.5"
                  >
                    <div className="flex items-center gap-2 min-w-0">
                      <span
                        className="w-2.5 h-2.5 rounded-sm shrink-0"
                        style={{ backgroundColor: item.color }}
                      />
                      <span className="truncate text-foreground">{item.name}</span>
                    </div>
                    <span className="font-mono tabular-nums text-muted-foreground shrink-0">
                      {item.value}{" "}
                      <span className="opacity-75">({pct.toFixed(0)}%)</span>
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        </div>

        <div className="bg-card border border-border rounded-lg p-4">
          <h3 className="text-sm font-medium mb-3">Ошибки по типам и уровням</h3>
          <ResponsiveContainer width="100%" height={barChartHeight}>
            <BarChart data={barData} layout="vertical" margin={{ top: 4, right: 16, bottom: 4, left: 4 }}>
              <XAxis
                type="number"
                tick={{ fontSize: 11, fill: "var(--color-muted-foreground)" }}
                axisLine={{ stroke: "var(--color-border)" }}
                tickLine={{ stroke: "var(--color-border)" }}
              />
              <YAxis
                type="category"
                dataKey="name"
                width={145}
                interval={0}
                tick={{ fontSize: 11, fill: "var(--color-muted-foreground)" }}
                axisLine={{ stroke: "var(--color-border)" }}
                tickLine={false}
              />
              <Tooltip
                contentStyle={TOOLTIP_CONTENT_STYLE}
                itemStyle={TOOLTIP_ITEM_STYLE}
                labelStyle={{ color: "var(--color-foreground)", fontWeight: 600, marginBottom: 4 }}
                cursor={{ fill: "color-mix(in srgb, var(--color-foreground) 6%, transparent)" }}
              />
              <Legend wrapperStyle={{ fontSize: "12px", color: "var(--color-muted-foreground)" }} />
              <Bar dataKey="L3" stackId="a" fill="#ef4444" />
              <Bar dataKey="L2" stackId="a" fill="#f59e0b" />
              <Bar dataKey="L1" stackId="a" fill="#eab308" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}

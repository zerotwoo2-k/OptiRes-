import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sns.set(style="whitegrid")
plt.rcParams['figure.dpi'] = 300

print("="*70)
print("📊 CONSTRUCTION PROJECT DATA ANALYSIS")
print("="*70)

# ======================================================
# 1️⃣ DATA LOADING
# ======================================================
print("\n[1/7] Loading data...")
try:
    P1 = pd.read_csv("P1_Final_Master.csv")
    P2 = pd.read_csv("P2_Final_Master.csv")
    P3 = pd.read_csv("P3_Final_Master.csv")
    print("✓ Successfully loaded 3 project files")
except FileNotFoundError as e:
    print(f"❌ File not found: {e}")
    exit()

# Add project identifiers
P1['project'] = 'P1'
P2['project'] = 'P2'
P3['project'] = 'P3'

# Concatenate into Global Master
global_master = pd.concat([P1, P2, P3], ignore_index=True)
print(f"✓ Combined dataset: {global_master.shape[0]} rows, {global_master.shape[1]} columns")

# ======================================================
# 2️⃣ DATA CLEANING & PREPROCESSING
# ======================================================
print("\n[2/7] Cleaning and preprocessing data...")

# Remove rows with missing task_id
initial_rows = len(global_master)
global_master = global_master[global_master['task_id'].notna()].copy()
print(f"  → Removed {initial_rows - len(global_master)} rows with missing task_id")

# Drop unnamed columns
unnamed_cols = [col for col in global_master.columns if 'Unnamed' in str(col)]
if unnamed_cols:
    global_master = global_master.drop(columns=unnamed_cols)
    print(f"  → Dropped {len(unnamed_cols)} unnamed columns")

# Standardize resource categories
global_master['resource_category'] = (
    global_master['resource_category']
    .str.lower()
    .replace({'materiel': 'material'})
)
print("  → Standardized resource categories to lowercase")

# Fill missing resource names
missing_names = global_master['resource_name'].isna().sum()
global_master['resource_name'] = global_master['resource_name'].fillna('Ouvriers étanchéité')
if missing_names > 0:
    print(f"  → Imputed {missing_names} missing resource names")

# Convert to appropriate types
global_master['start_month'] = global_master['start_month'].astype(int)
global_master['end_month'] = global_master['end_month'].astype(int)
global_master['duration_months'] = global_master['duration_months'].astype(float)
global_master['qty_required'] = global_master['qty_required'].astype(float)

# Remove duplicates
duplicates = global_master.duplicated().sum()
global_master = global_master.drop_duplicates()
if duplicates > 0:
    print(f"  → Removed {duplicates} duplicate records")

print(f"✓ Clean dataset: {len(global_master)} records")

# ======================================================
# 3️⃣ TASK EXPANSION (Month-Level Granularity)
# ======================================================
print("\n[3/7] Expanding tasks to monthly granularity...")

expanded_rows = []
for idx, row in global_master.iterrows():
    start = int(row['start_month'])
    end = int(row['end_month'])
    for month in range(start, end + 1):
        new_row = row.copy()
        new_row['month'] = month
        expanded_rows.append(new_row)

global_master_expanded = pd.DataFrame(expanded_rows)
global_master_expanded.reset_index(drop=True, inplace=True)

# Reorder columns
cols = ['task_id', 'task_name', 'project', 'month', 'resource_category', 'resource_name', 'qty_required']
global_master_expanded = global_master_expanded[cols]

print(f"✓ Expanded to {len(global_master_expanded)} month-level records")
global_master_expanded.to_csv('Global_Master_Expanded.csv', index=False)
print("✓ Saved: Global_Master_Expanded.csv")

# ======================================================
# 4️⃣ COST INTEGRATION & CALCULATION
# ======================================================
print("\n[4/7] Integrating cost data and calculating expenses...")

# Load unit cost files
hr = pd.read_csv("hr_unit_costs.csv")
machines = pd.read_csv("machines_unit_costs.csv")
materials = pd.read_csv("materiel_unit_costs.csv")

# Harmonize column names
hr.rename(columns={"role": "resource_name"}, inplace=True)
machines.rename(columns={"machine_name": "resource_name"}, inplace=True)
materials.rename(columns={"material_name": "resource_name"}, inplace=True)

# Combine all cost data
cost_df = pd.concat([hr, machines, materials], axis=0, ignore_index=True)

# Merge with expanded data
global_master_with_costs = global_master_expanded.merge(
    cost_df, 
    on=["resource_category", "resource_name"], 
    how="left"
)

# Cost calculation function
def compute_cost(row):
    if pd.isna(row.get("operating_cost_per_month_DA")) and pd.isna(row.get("operating_cost_per_day_DA")) and pd.isna(row.get("unit_price_DA")):
        return 0
    
    if row["resource_category"] == "human":
        cost_per_month = row.get("operating_cost_per_month_DA", 0)
        return row["qty_required"] * cost_per_month if not pd.isna(cost_per_month) else 0
    if row["resource_category"] == "machine":
        cost_per_day = row.get("operating_cost_per_day_DA", 0)
        return row["qty_required"] * cost_per_day * 30 if not pd.isna(cost_per_day) else 0
    if row["resource_category"] == "material":
        unit_price = row.get("unit_price_DA", 0)
        return row["qty_required"] * unit_price if not pd.isna(unit_price) else 0
    return 0

global_master_with_costs["row_cost_DA"] = global_master_with_costs.apply(compute_cost, axis=1)

# Aggregate to task level
tasks_full = (
    global_master_with_costs.groupby(["task_id", "task_name", "project", "resource_category", "resource_name"])
    .agg(
        start_month=("month", "min"),
        end_month=("month", "max"),
        qty_required=("qty_required", "first"),
        task_cost_DA=("row_cost_DA", "sum")
    )
    .reset_index()
)

tasks_full["duration_months"] = tasks_full["end_month"] - tasks_full["start_month"] + 1

print(f"✓ Calculated costs for {len(tasks_full)} task-resource combinations")
tasks_full.to_csv("task_costs.csv", index=False)
print("✓ Saved: task_costs.csv")

# ======================================================
# 5️⃣ STATISTICAL ANALYSIS
# ======================================================
print("\n[5/7] Performing statistical analysis...")

# 5.1 Cost Analysis by Project
project_costs = tasks_full.groupby('project')['task_cost_DA'].sum().reset_index()
project_costs['percentage'] = (project_costs['task_cost_DA'] / project_costs['task_cost_DA'].sum()) * 100

print("\n" + "="*70)
print("💰 COST ANALYSIS BY PROJECT")
print("="*70)
total_cost = project_costs['task_cost_DA'].sum()
print(f"Total Cost: {total_cost:,.2f} DA\n")
for _, row in project_costs.iterrows():
    print(f"{row['project']}: {row['task_cost_DA']:>15,.2f} DA ({row['percentage']:>5.1f}%)")

# 5.2 Cost by Resource Category
category_costs = tasks_full.groupby('resource_category')['task_cost_DA'].sum().sort_values(ascending=False)
print("\n" + "="*70)
print("📦 COST BREAKDOWN BY RESOURCE CATEGORY")
print("="*70)
for category, cost in category_costs.items():
    pct = (cost / total_cost) * 100
    print(f"{category.capitalize()}: {cost:>15,.2f} DA ({pct:>5.1f}%)")

# 5.3 Pareto Analysis (80/20 Rule)
resource_costs = tasks_full.groupby('resource_name')['task_cost_DA'].sum().sort_values(ascending=False).reset_index()
resource_costs['cumulative_cost'] = resource_costs['task_cost_DA'].cumsum()
resource_costs['cumulative_pct'] = (resource_costs['cumulative_cost'] / total_cost) * 100
resource_costs['cost_pct'] = (resource_costs['task_cost_DA'] / total_cost) * 100

# Find 80% threshold
pareto_80 = resource_costs[resource_costs['cumulative_pct'] <= 80]
print("\n" + "="*70)
print("📊 PARETO ANALYSIS (80/20 RULE)")
print("="*70)
print(f"{len(pareto_80)} resources ({len(pareto_80)/len(resource_costs)*100:.1f}%) = 80% of costs\n")
print("TOP 10 CRITICAL RESOURCES:")
print("-"*70)
for idx, row in resource_costs.head(10).iterrows():
    print(f"{idx+1:2d}. {row['resource_name']:<30s} {row['task_cost_DA']:>15,.0f} DA ({row['cost_pct']:>5.1f}%) [Cum: {row['cumulative_pct']:>5.1f}%]")

# 5.4 Monthly Demand Statistics
monthly_by_resource = global_master_expanded.groupby(
    ['project', 'resource_category', 'resource_name', 'month']
)['qty_required'].sum().reset_index()

monthly_demand = global_master_expanded.groupby('month')['qty_required'].sum()
print("\n" + "="*70)
print("📈 MONTHLY DEMAND STATISTICS")
print("="*70)
print(f"Mean:             {monthly_demand.mean():>12,.2f} units")
print(f"Std Deviation:    {monthly_demand.std():>12,.2f} units")
print(f"Coefficient of Variation: {(monthly_demand.std()/monthly_demand.mean())*100:>6.1f}%")
print(f"Maximum:          {monthly_demand.max():>12,.2f} units (Month {monthly_demand.idxmax()})")
print(f"Minimum:          {monthly_demand.min():>12,.2f} units (Month {monthly_demand.idxmin()})")

# 5.5 Normality Tests (Shapiro-Wilk)
print("\n" + "="*70)
print("🔬 NORMALITY TESTS (Shapiro-Wilk)")
print("="*70)
for category in ['human', 'machine', 'material']:
    cat_data = global_master_expanded[global_master_expanded['resource_category']==category]['qty_required']
    if len(cat_data) > 3:
        w_stat, p_value = stats.shapiro(cat_data.sample(min(5000, len(cat_data))))
        distribution = "Normal" if p_value > 0.05 else "Non-normal"
        print(f"{category.capitalize():10s}: W={w_stat:.4f}, p={p_value:.4f} ({distribution})")

# 5.6 Coefficient of Variation by Category
print("\n" + "="*70)
print("📊 COEFFICIENT OF VARIATION (Stability)")
print("="*70)
for category in ['human', 'machine', 'material']:
    cat_data = global_master_expanded[global_master_expanded['resource_category']==category]['qty_required']
    cv = (cat_data.std() / cat_data.mean()) * 100
    stability = "Highly Stable" if cv < 20 else ("Stable" if cv < 30 else "Moderate")
    print(f"{category.capitalize():10s}: CV = {cv:>6.2f}% ({stability})")

# ======================================================
# 6️⃣ RESOURCE CONFLICT ANALYSIS
# ======================================================
print("\n[6/7] Analyzing resource conflicts...")

# Build monthly activity matrix
records = []
for _, row in tasks_full.iterrows():
    for m in range(row.start_month, row.end_month + 1):
        records.append({
            "month": m,
            "task_id": row.task_id,
            "project": row.project,
            "resource_category": row.resource_category,
            "resource_name": row.resource_name,
            "qty_required": row.qty_required
        })

monthly = pd.DataFrame(records)
monthly.to_csv("monthly_usage_matrix.csv", index=False)

# Conflict detection
conflicts = monthly.groupby(["resource_category", "resource_name", "month"]).qty_required.sum().reset_index()
conflicts["is_conflict"] = conflicts["qty_required"] > conflicts.qty_required.median()

conflict_summary = conflicts[conflicts["is_conflict"]==True]
print("\n" + "="*70)
print("⚠️  RESOURCE CONFLICT ANALYSIS")
print("="*70)
print(f"Total Conflict Instances: {len(conflict_summary)}")
print(f"Resources Affected: {conflict_summary['resource_name'].nunique()}")

# Most conflicted resources
conflict_count = conflict_summary.groupby('resource_name').size().sort_values(ascending=False)
print("\nMOST CONFLICTED RESOURCES:")
for resource, count in conflict_count.head(10).items():
    print(f"  • {resource}: {count} months")

conflicts.to_csv("resource_conflicts.csv", index=False)
print("\n✓ Saved: resource_conflicts.csv")
print("✓ Saved: monthly_usage_matrix.csv")

# Descriptive stats per resource
descriptive_stats = monthly_by_resource.groupby(
    ['project', 'resource_category', 'resource_name']
)['qty_required'].agg(['sum', 'mean', 'min', 'max']).reset_index()
descriptive_stats.to_csv('Descriptive_Stats_Per_Resource.csv', index=False)
print("✓ Saved: Descriptive_Stats_Per_Resource.csv")

# ======================================================
# 7️⃣ VISUALIZATIONS
# ======================================================
print("\n[7/7] Generating visualizations...")

# 7.1 Cost Breakdown by Project
fig, ax = plt.subplots(figsize=(10, 6))
colors = ['#3498db', '#e74c3c', '#2ecc71']
bars = ax.bar(project_costs['project'], project_costs['task_cost_DA'], color=colors)
ax.set_title('Total Cost by Project', fontsize=16, fontweight='bold')
ax.set_ylabel('Cost (DA)', fontsize=12)
ax.set_xlabel('Project', fontsize=12)
for bar, pct in zip(bars, project_costs['percentage']):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{pct:.1f}%', ha='center', va='bottom', fontweight='bold')
plt.ticklabel_format(style='plain', axis='y')
plt.tight_layout()
plt.savefig("cost_breakdown_by_project.png", dpi=300, bbox_inches='tight')
print("  ✓ cost_breakdown_by_project.png")
plt.close()

# 7.2 Cost by Resource Category
fig, ax = plt.subplots(figsize=(10, 6))
category_costs_sorted = category_costs.sort_values(ascending=True)
colors_cat = ['#9b59b6', '#f39c12', '#16a085']
bars = ax.barh(category_costs_sorted.index, category_costs_sorted.values, color=colors_cat)
ax.set_title('Cost Breakdown by Resource Category', fontsize=16, fontweight='bold')
ax.set_xlabel('Cost (DA)', fontsize=12)
plt.ticklabel_format(style='plain', axis='x')
plt.tight_layout()
plt.savefig("cost_by_category.png", dpi=300, bbox_inches='tight')
print("  ✓ cost_by_category.png")
plt.close()

# 7.3 Pareto Chart
fig, ax1 = plt.subplots(figsize=(14, 7))
x_pos = np.arange(len(resource_costs.head(15)))
ax1.bar(x_pos, resource_costs.head(15)['task_cost_DA'], color='steelblue', alpha=0.7)
ax1.set_xlabel('Resource', fontsize=12)
ax1.set_ylabel('Cost (DA)', fontsize=12, color='steelblue')
ax1.tick_params(axis='y', labelcolor='steelblue')
ax1.set_xticks(x_pos)
ax1.set_xticklabels(resource_costs.head(15)['resource_name'], rotation=45, ha='right')

ax2 = ax1.twinx()
ax2.plot(x_pos, resource_costs.head(15)['cumulative_pct'], color='red', marker='o', linewidth=2)
ax2.axhline(y=80, color='green', linestyle='--', linewidth=2, label='80% Threshold')
ax2.set_ylabel('Cumulative % of Total Cost', fontsize=12, color='red')
ax2.tick_params(axis='y', labelcolor='red')
ax2.set_ylim([0, 100])
ax2.legend()

plt.title('Pareto Analysis: Top 15 Resources (80/20 Rule)', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig("pareto_analysis.png", dpi=300, bbox_inches='tight')
print("  ✓ pareto_analysis.png")
plt.close()

# 7.4 Monthly Demand Trend
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(monthly_demand.index, monthly_demand.values, marker='o', linewidth=2, markersize=8, color='#e74c3c')
ax.fill_between(monthly_demand.index, monthly_demand.values, alpha=0.3, color='#e74c3c')
ax.set_title('Monthly Resource Demand Trend', fontsize=16, fontweight='bold')
ax.set_xlabel('Month', fontsize=12)
ax.set_ylabel('Total Quantity Required', fontsize=12)
ax.grid(True, alpha=0.3)

# Add trend line
z = np.polyfit(monthly_demand.index, monthly_demand.values, 1)
p = np.poly1d(z)
ax.plot(monthly_demand.index, p(monthly_demand.index), "r--", alpha=0.8, linewidth=2, label=f'Trend: {z[0]:.2f}x + {z[1]:.2f}')
ax.legend()
plt.tight_layout()
plt.savefig("monthly_demand_trend.png", dpi=300, bbox_inches='tight')
print("  ✓ monthly_demand_trend.png")
plt.close()

# 7.5 Resource Heatmap
pivot_load = monthly.pivot_table(
    index="resource_name", columns="month",
    values="qty_required", aggfunc="sum", fill_value=0)

# Select top 20 resources by total usage
top_resources = pivot_load.sum(axis=1).nlargest(20).index
pivot_load_top = pivot_load.loc[top_resources]

fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(pivot_load_top, cmap="YlOrRd", annot=False, fmt=".0f", cbar_kws={'label': 'Quantity Required'})
ax.set_title('Monthly Resource Load Heatmap (Top 20 Resources)', fontsize=16, fontweight='bold')
ax.set_xlabel('Month', fontsize=12)
ax.set_ylabel('Resource Name', fontsize=12)
plt.tight_layout()
plt.savefig("resource_heatmap.png", dpi=300, bbox_inches='tight')
print("  ✓ resource_heatmap.png")
plt.close()

# 7.6 Conflict Visualization
if len(conflict_summary) > 0:
    conflict_by_month = conflict_summary.groupby('month').size()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(conflict_by_month.index, conflict_by_month.values, color='#e74c3c', alpha=0.7)
    ax.set_title('Resource Conflicts by Month', fontsize=16, fontweight='bold')
    ax.set_xlabel('Month', fontsize=12)
    ax.set_ylabel('Number of Conflicts', fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig("conflicts_by_month.png", dpi=300, bbox_inches='tight')
    print("  ✓ conflicts_by_month.png")
    plt.close()

# 7.7 Gantt Chart
gantt_df = tasks_full[["task_id", "start_month", "duration_months"]].drop_duplicates(subset="task_id")
gantt_df = gantt_df.sort_values("start_month").head(30)  # Top 30 tasks
gantt_df["finish"] = gantt_df["start_month"] + gantt_df["duration_months"]

fig, ax = plt.subplots(figsize=(12, 8))
colors_gantt = plt.cm.Set3(np.linspace(0, 1, len(gantt_df)))
ax.barh(range(len(gantt_df)), gantt_df['duration_months'], left=gantt_df['start_month'], color=colors_gantt)
ax.set_yticks(range(len(gantt_df)))
ax.set_yticklabels(gantt_df['task_id'], fontsize=8)
ax.set_xlabel("Month", fontsize=12)
ax.set_ylabel("Task ID", fontsize=12)
ax.set_title("Project Gantt Chart (Top 30 Tasks)", fontsize=16, fontweight='bold')
ax.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig("gantt_chart.png", dpi=300, bbox_inches='tight')
print("  ✓ gantt_chart.png")
plt.close()

# ======================================================
# 8️⃣ FINAL SUMMARY
# ======================================================
print("\n" + "="*70)
print("✅ ANALYSIS COMPLETE!")
print("="*70)
print("\n📁 OUTPUT FILES:")
print("  CSV Files:")
print("    • Global_Master_Expanded.csv")
print("    • task_costs.csv")
print("    • monthly_usage_matrix.csv")
print("    • resource_conflicts.csv")
print("    • Descriptive_Stats_Per_Resource.csv")
print("\n  📊 Visualizations:")
print("    • cost_breakdown_by_project.png")
print("    • cost_by_category.png")
print("    • pareto_analysis.png")
print("    • monthly_demand_trend.png")
print("    • resource_heatmap.png")
print("    • conflicts_by_month.png")
print("    • gantt_chart.png")
print("\n" + "="*70)
print("📄 Ready for report integration!")
print("="*70)
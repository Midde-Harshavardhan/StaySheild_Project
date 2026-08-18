import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

CSV_PATH = r"C:\Users\likhi\OneDrive\Desktop\ML_Project\hotel_bookings.csv.zip"

sns.set_style("whitegrid")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)


def show(title=""):
    if title:
        plt.suptitle(title)
    plt.tight_layout()
    plt.show()
    plt.close("all")


# 1. LOAD DATA
if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(
        f"CSV not found at '{CSV_PATH}'. Update CSV_PATH at the top of the script."
    )

data = pd.read_csv(CSV_PATH)

print("=" * 80)
print("1. DATA LOADED")
print("=" * 80)
print("Shape:", data.shape)
print("\nFirst 5 rows:\n", data.head())


# 2. BASIC INFO / STRUCTURE
print("\n" + "=" * 80)
print("2. BASIC INFO")
print("=" * 80)

print(data.info())
print("\nColumns dtypes:\n", data.dtypes)
print("\nDescribe (numeric):\n", data.describe())
print("\nDescribe (categorical):\n", data.describe(include="object"))


# 3. MISSING VALUES
print("\n" + "=" * 80)
print("3. MISSING VALUES")
print("=" * 80)

missing = data.isnull().sum()
missing_pct = (missing / len(data)) * 100

missing_df = pd.DataFrame({"missing_count": missing,"missing_pct": missing_pct})

missing_df = missing_df[missing_df["missing_count"] > 0].sort_values("missing_pct", ascending=False)

print(missing_df)

# Missing value bar plot
if not missing_df.empty:
    plt.figure(figsize=(10, 5), dpi=100)

    sns.barplot(x=missing_df.index,y=missing_df["missing_pct"] )

    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Missing %")
    plt.xlabel("Column")
    plt.title("Missing Values by Column")
    show()


# Appropriate filling for numeric NaNs
numeric_cols = data.select_dtypes(include=[np.number]).columns

for col in numeric_cols:
    if data[col].isnull().sum() > 0:
        data[col] = data[col].fillna(data[col].median())

print("\nNumeric missing values filled using median.")


# 4. DUPLICATE ROWS
print("\n" + "=" * 80)
print("4. DUPLICATE ROWS")
print("=" * 80)

print("Duplicate rows:", data.duplicated().sum())


# 5. BOOKING CANCELLATION DISTRIBUTION
print("\n" + "=" * 80)
print("5. BOOKING CANCELLATION DISTRIBUTION")
print("=" * 80)

print(data["is_canceled"].value_counts())

plt.figure(dpi=125)

sns.countplot(
    x="is_canceled",
    data=data
)

plt.xlabel("Cancellation Status (0 = Not Canceled, 1 = Canceled)")
plt.ylabel("Count")
plt.title("Booking Cancellation Distribution")

show()


# 6. NUMERIC FEATURE DISTRIBUTIONS
print("\n" + "=" * 80)
print("6. NUMERIC FEATURE DISTRIBUTIONS")
print("=" * 80)

hist_cols = [
    "lead_time",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "adr"
]

hist_cols = [c for c in hist_cols if c in data.columns]

data[hist_cols].hist(
    figsize=(14, 10),
    bins=40
)

show("Numeric Feature Distributions")


# Individual ADR distribution with mean
if "adr" in data.columns:

    plt.figure(figsize=(10, 5), dpi=125)

    sns.histplot(
        data=data["adr"],
        kde=True
    )

    plt.axvline(
        x=np.mean(data["adr"]),
        color="green",
        linestyle="--",
        label="Mean ADR"
    )

    plt.legend()
    plt.title("ADR Distribution with Mean")
    plt.xlabel("ADR")
    plt.ylabel("Count")

    show()


# 7. OUTLIER DETECTION
print("\n" + "=" * 80)
print("7. OUTLIER DETECTION (BOXPLOTS)")
print("=" * 80)

box_cols = [
    "lead_time",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "total_of_special_requests",
    "adr"
]

box_cols = [c for c in box_cols if c in data.columns]

for col in box_cols:

    plt.figure(figsize=(10, 4), dpi=100)

    sns.boxplot(
        x=data[col],
        color="skyblue"
    )

    plt.title(
        f"Boxplot for {col}",
        fontsize=14
    )

    plt.xlabel(col)

    show()


# 8. CORRELATION ANALYSIS
print("\n" + "=" * 80)
print("8. CORRELATION ANALYSIS")
print("=" * 80)

corr = data.select_dtypes(
    include=[np.number]
).corr()

print(np.round(corr, 2))

plt.figure(
    figsize=(16, 12),
    dpi=100
)

sns.heatmap(
    np.round(corr, 2),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Hotel Booking Correlation Heatmap")

show()


# Correlation with cancellation status
if "is_canceled" in corr.columns:

    cancellation_corr = (
        corr["is_canceled"]
        .sort_values(ascending=False)
    )

    print("\nCorrelation with is_canceled:")
    print(np.round(cancellation_corr, 2))

    plt.figure(figsize=(10, 6), dpi=100)

    cancellation_corr.drop(
        "is_canceled"
    ).plot(
        kind="bar"
    )

    plt.title("Correlation of Features with Booking Cancellation")
    plt.xlabel("Features")
    plt.ylabel("Correlation with is_canceled")
    plt.xticks(rotation=45, ha="right")

    show()


# 9. RELATIONSHIP PLOTS
print("\n" + "=" * 80)
print("9. RELATIONSHIP PLOTS")
print("=" * 80)


# Lead Time vs ADR
if "lead_time" in data.columns and "adr" in data.columns:

    plt.figure(
        figsize=(12, 6),
        dpi=100
    )

    sns.regplot(
        data=data,
        x="lead_time",
        y="adr",
        color="red",
        scatter_kws={"alpha": 0.3}
    )

    plt.title("Lead Time vs ADR")
    plt.xlabel("Lead Time")
    plt.ylabel("ADR")

    show()


# Total Special Requests vs ADR
if (
    "total_of_special_requests" in data.columns
    and "adr" in data.columns
):

    plt.figure(
        figsize=(12, 6),
        dpi=100
    )

    sns.regplot(
        data=data,
        x="total_of_special_requests",
        y="adr",
        color="red"
    )

    plt.title(
        "Total Special Requests vs ADR"
    )

    plt.xlabel("Total Special Requests")
    plt.ylabel("ADR")

    show()


# 10. CATEGORICAL FEATURE COUNTS
print("\n" + "=" * 80)
print("10. CATEGORICAL FEATURE COUNTS")
print("=" * 80)

cat_cols = [
    "hotel",
    "meal",
    "market_segment",
    "distribution_channel",
    "customer_type",
    "deposit_type",
    "reservation_status"
]

cat_cols = [
    c for c in cat_cols
    if c in data.columns
]

for col in cat_cols:

    print(f"\n--- {col} ---")
    print(data[col].value_counts())

    plt.figure(
        figsize=(10, 5),
        dpi=125
    )

    order = data[col].value_counts().index

    sns.countplot(
        data=data,
        x=col,
        order=order
    )

    plt.xlabel(col)
    plt.ylabel("Count")

    plt.xticks(
        rotation=45,
        ha="right"
    )

    plt.title(
        f"Count Plot of {col}"
    )

    show()


# 11. HOTEL TYPE VS CANCELLATION STATUS
print("\n" + "=" * 80)
print("11. HOTEL TYPE VS CANCELLATION STATUS")
print("=" * 80)

if (
    "hotel" in data.columns
    and "is_canceled" in data.columns
):

    plt.figure(
        figsize=(8, 5),
        dpi=120
    )

    sns.countplot(
        data=data,
        x="hotel",
        hue="is_canceled"
    )

    plt.title(
        "Hotel Type vs Cancellation Status"
    )

    plt.xlabel("Hotel Type")
    plt.ylabel("Count")

    show()


# 12. MARKET SEGMENT / CUSTOMER TYPE VS CANCELLATION STATUS
print("\n" + "=" * 80)
print("12. MARKET SEGMENT / CUSTOMER TYPE VS CANCELLATION STATUS")
print("=" * 80)


# Market Segment vs Cancellation
if (
    "market_segment" in data.columns
    and "is_canceled" in data.columns
):

    plt.figure(
        figsize=(12, 6),
        dpi=125
    )

    sns.countplot(
        data=data,
        x="market_segment",
        hue="is_canceled"
    )

    plt.title(
        "Market Segment vs Cancellation Status"
    )

    plt.xlabel("Market Segment")
    plt.ylabel("Count")

    plt.xticks(
        rotation=45,
        ha="right"
    )

    show()


# Customer Type vs Cancellation
if (
    "customer_type" in data.columns
    and "is_canceled" in data.columns
):

    plt.figure(
        figsize=(10, 6),
        dpi=125
    )

    sns.countplot(
        data=data,
        x="customer_type",
        hue="is_canceled"
    )

    plt.title(
        "Customer Type vs Cancellation Status"
    )

    plt.xlabel("Customer Type")
    plt.ylabel("Count")

    plt.xticks(
        rotation=45,
        ha="right"
    )

    show()


# 13. MONTHLY BOOKING TREND
print("\n" + "=" * 80)
print("13. MONTHLY BOOKING TREND")
print("=" * 80)

if "arrival_date_month" in data.columns:

    month_order = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December"
    ]

    monthly_bookings = (
        data.groupby("arrival_date_month")
        .size()
        .reindex(month_order)
    )

    print("\nTotal bookings by arrival month:")
    print(monthly_bookings)

    plt.figure(
        figsize=(12, 6),
        dpi=120
    )

    plt.plot(
        monthly_bookings.index,
        monthly_bookings.values,
        marker="o",
        linewidth=2
    )

    plt.title(
        "Monthly Hotel Booking Trend"
    )

    plt.xlabel("Arrival Month")
    plt.ylabel("Number of Bookings")

    plt.xticks(
        rotation=45,
        ha="right"
    )

    show()


# 14. ADR ANALYSIS
print("\n" + "=" * 80)
print("14. ADR ANALYSIS")
print("=" * 80)

if "adr" in data.columns:

    # ADR distribution
    plt.figure(
        figsize=(10, 5),
        dpi=125
    )

    sns.histplot(
        data["adr"],
        kde=True
    )

    plt.title(
        "ADR Distribution"
    )

    plt.xlabel("ADR")
    plt.ylabel("Count")

    show()


    # ADR by hotel type
    if "hotel" in data.columns:

        plt.figure(
            figsize=(8, 5),
            dpi=120
        )

        sns.boxplot(
            data=data,
            x="hotel",
            y="adr"
        )

        plt.title(
            "ADR by Hotel Type"
        )

        plt.xlabel("Hotel Type")
        plt.ylabel("ADR")

        show()


    # ADR by market segment
    if "market_segment" in data.columns:

        plt.figure(
            figsize=(12, 6),
            dpi=120
        )

        sns.boxplot(
            data=data,
            x="market_segment",
            y="adr"
        )

        plt.title(
            "ADR by Market Segment"
        )

        plt.xlabel("Market Segment")
        plt.ylabel("ADR")

        plt.xticks(
            rotation=45,
            ha="right"
        )

        show()


# 15. PAIRPLOT
print("\n" + "=" * 80)
print("15. PAIRPLOT")
print("=" * 80)

pair_cols = [
    "lead_time",
    "adr",
    "total_of_special_requests",
    "stays_in_week_nights",
    "is_canceled"
]

pair_cols = [
    c for c in pair_cols
    if c in data.columns
]

if len(pair_cols) == 5:

    sample_data = data[pair_cols].sample(
        n=min(1000, len(data)),
        random_state=42
    )

    sns.pairplot(
        sample_data,
        hue="is_canceled",
        diag_kind="hist",
        corner=True
    )

    plt.suptitle(
        "Pairplot of Hotel Booking Features",
        y=1.02
    )

    plt.show()


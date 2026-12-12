import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from io import StringIO

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="CSV Data Explorer",
    page_icon="📊",
    layout="wide"
)

st.title("📊 CSV Data Explorer & Auto-EDA")
st.write(
    "Upload a CSV file to inspect, clean, analyze, "
    "visualize, and download your dataset."
)

# --------------------------------------------------
# CSV FILE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload your CSV file",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Please upload a CSV file to get started.")
    st.stop()

try:
    # Read the uploaded file
    df = pd.read_csv(uploaded_file)

    if df.empty:
        st.warning("The uploaded CSV has no data rows.")
        st.stop()

    if len(df.columns) == 0:
        st.warning("The uploaded CSV does not contain any columns.")
        st.stop()

    st.success("CSV uploaded successfully!")

    original_df = df.copy()

    # --------------------------------------------------
    # 1. DATASET OVERVIEW
    # --------------------------------------------------

    st.header("1. Dataset Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Rows", f"{df.shape[0]:,}")

    with col2:
        st.metric("Total Columns", f"{df.shape[1]:,}")

    with col3:
        st.metric("Duplicate Rows", f"{df.duplicated().sum():,}")

    # --------------------------------------------------
    # 2. DATASET PREVIEW
    # --------------------------------------------------

    st.header("2. Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    # --------------------------------------------------
    # 3. DATASET INFORMATION
    # --------------------------------------------------

    st.header("3. Dataset Information")

    info_df = pd.DataFrame({
        "Column Name": df.columns.astype(str),
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values,
        "Unique Values": df.nunique(dropna=True).values
    })

    st.dataframe(info_df, use_container_width=True, hide_index=True)

    # --------------------------------------------------
    # 4. AUTOMATIC DATA CLEANING
    # --------------------------------------------------

    st.header("4. Automatic Data Cleaning")
    st.write("Choose how missing values should be handled.")

    cleaned_df = original_df.copy()

    # Normalize column names
    cleaned_df.columns = cleaned_df.columns.astype(str).str.strip()

    # Replace blank/whitespace-only strings with NaN
    text_columns = cleaned_df.select_dtypes(
        include=["object", "string"]
    ).columns

    for column in text_columns:
        cleaned_df[column] = cleaned_df[column].replace(
            r"^\s*$", np.nan, regex=True
        )

    # Remove completely empty columns
    empty_columns = cleaned_df.columns[
        cleaned_df.isna().all()
    ].tolist()

    cleaned_df = cleaned_df.drop(columns=empty_columns)

    # Remove duplicate rows
    duplicates_removed = int(cleaned_df.duplicated().sum())
    cleaned_df = cleaned_df.drop_duplicates().copy()

    rows_before_cleaning = len(cleaned_df)
    missing_before = int(cleaned_df.isna().sum().sum())

    # User-selectable cleaning methods
    method_col1, method_col2 = st.columns(2)

    with method_col1:
        numeric_method = st.selectbox(
            "Numerical missing-value method",
            ["Median", "Mean", "Drop rows"]
        )

    with method_col2:
        categorical_method = st.selectbox(
            "Categorical missing-value method",
            ["Mode", "Drop rows"]
        )

    cleaning_report = []

    # Numerical columns
    numeric_columns_for_cleaning = cleaned_df.select_dtypes(
        include=np.number
    ).columns.tolist()

    for column in numeric_columns_for_cleaning:
        missing_count = int(cleaned_df[column].isna().sum())

        if missing_count == 0:
            continue

        if numeric_method == "Drop rows":
            cleaned_df = cleaned_df.dropna(subset=[column]).copy()
            cleaning_report.append({
                "Column": column,
                "Method": "Drop rows",
                "Values Filled": 0,
                "Rows Removed": missing_count
            })

        else:
            if numeric_method == "Median":
                fill_value = cleaned_df[column].median()
            else:
                fill_value = cleaned_df[column].mean()

            # An entirely missing or non-finite numeric column
            # cannot be imputed with a meaningful mean/median.
            if pd.notna(fill_value) and np.isfinite(fill_value):
                cleaned_df[column] = cleaned_df[column].fillna(fill_value)
                cleaning_report.append({
                    "Column": column,
                    "Method": f"{numeric_method} imputation",
                    "Values Filled": missing_count,
                    "Rows Removed": 0
                })

    # Categorical columns (re-evaluated after any row drops)
    categorical_columns_for_cleaning = cleaned_df.select_dtypes(
        include=["object", "category", "bool", "string"]
    ).columns.tolist()

    for column in categorical_columns_for_cleaning:
        missing_count = int(cleaned_df[column].isna().sum())

        if missing_count == 0:
            continue

        if categorical_method == "Drop rows":
            cleaned_df = cleaned_df.dropna(subset=[column]).copy()
            cleaning_report.append({
                "Column": column,
                "Method": "Drop rows",
                "Values Filled": 0,
                "Rows Removed": missing_count
            })
        else:
            mode_values = cleaned_df[column].mode(dropna=True)

            if not mode_values.empty:
                cleaned_df[column] = cleaned_df[column].fillna(
                    mode_values.iloc[0]
                )
                cleaning_report.append({
                    "Column": column,
                    "Method": "Mode imputation",
                    "Values Filled": missing_count,
                    "Rows Removed": 0
                })

    missing_after = int(cleaned_df.isna().sum().sum())
    rows_after_cleaning = len(cleaned_df)
    rows_removed_by_cleaning = rows_before_cleaning - rows_after_cleaning

    # --------------------------------------------------
    # CLEANING RESULTS
    # --------------------------------------------------

    st.subheader("Cleaning Summary")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Missing Before", f"{missing_before:,}")
    c2.metric("Missing After", f"{missing_after:,}")
    c3.metric("Duplicates Removed", f"{duplicates_removed:,}")
    c4.metric("Empty Columns Removed", f"{len(empty_columns):,}")

    st.caption(
        f"Rows after cleaning: {rows_after_cleaning:,} "
        f"(rows removed by missing-value rules: "
        f"{rows_removed_by_cleaning:,})."
    )

    if empty_columns:
        st.info("Removed completely empty columns: " + ", ".join(empty_columns))

    if cleaning_report:
        st.subheader("Cleaning Report")
        report_df = pd.DataFrame(cleaning_report)
        st.dataframe(report_df, use_container_width=True, hide_index=True)
    else:
        st.info("No missing-value cleaning was required.")

    if missing_after > 0:
        st.warning(
            "Some missing values remain. They may be in unsupported data "
            "types or columns that could not be imputed because no valid "
            "mean, median, or mode was available."
        )

    st.subheader("Cleaned Dataset Preview")
    st.dataframe(cleaned_df.head(10), use_container_width=True)

    # --------------------------------------------------
    # 5. SUMMARY STATISTICS
    # --------------------------------------------------

    st.header("5. Summary Statistics")

    numeric_columns = cleaned_df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = cleaned_df.select_dtypes(
        include=["object", "category", "bool", "string"]
    ).columns.tolist()

    st.subheader("Numerical Analysis")

    if numeric_columns and not cleaned_df.empty:
        numerical_stats = []

        for column in numeric_columns:
            series = cleaned_df[column].dropna()
            modes = series.mode()

            numerical_stats.append({
                "Column": column,
                "Count": int(series.count()),
                "Mean": series.mean(),
                "Median": series.median(),
                "Mode": modes.iloc[0] if not modes.empty else np.nan,
                "Std Dev": series.std(),
                "Variance": series.var(),
                "Minimum": series.min(),
                "25%": series.quantile(0.25),
                "50%": series.quantile(0.50),
                "75%": series.quantile(0.75),
                "Maximum": series.max()
            })

        numerical_stats_df = pd.DataFrame(numerical_stats)
        st.dataframe(
            numerical_stats_df.round(2),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No numerical columns available for summary statistics.")

    st.subheader("Categorical Analysis")

    if categorical_columns:
        categorical_stats = []

        for column in categorical_columns:
            series = cleaned_df[column].dropna()
            modes = series.mode()
            value_counts = series.value_counts(dropna=True)

            categorical_stats.append({
                "Column": column,
                "Count": int(series.count()),
                "Unique Values": int(series.nunique()),
                "Most Frequent": modes.iloc[0] if not modes.empty else None,
                "Frequency": int(value_counts.iloc[0]) if not value_counts.empty else 0
            })

        categorical_stats_df = pd.DataFrame(categorical_stats)
        st.dataframe(
            categorical_stats_df,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Category Frequency Distribution")

        selected_category = st.selectbox(
            "Select a categorical column",
            categorical_columns,
            key="category_stats"
        )

        frequency_df = (
            cleaned_df[selected_category]
            .value_counts(dropna=True)
            .rename_axis("Category")
            .reset_index(name="Frequency")
        )

        if not frequency_df.empty:
            frequency_df["Percentage"] = (
                frequency_df["Frequency"]
                / frequency_df["Frequency"].sum()
                * 100
            ).round(2)

        st.dataframe(
            frequency_df,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No categorical columns available for analysis.")

    # --------------------------------------------------
    # 6. AUTOMATIC DATA VISUALIZATION
    # --------------------------------------------------

    st.header("6. Automatic Data Visualization")

    if cleaned_df.empty:
        st.warning("The cleaned dataset has no rows. Visualizations are unavailable.")
    else:
        # Histograms
        st.subheader("1. Numerical Data Distribution")

        if numeric_columns:
            selected_hist = st.selectbox(
                "Select a column for the histogram",
                numeric_columns,
                key="hist_column"
            )

            hist_data = cleaned_df[selected_hist].dropna()

            if not hist_data.empty:
                fig, ax = plt.subplots(figsize=(9, 4))
                sns.histplot(data=hist_data, kde=True, ax=ax)
                ax.set_title(f"Distribution of {selected_hist}")
                ax.set_xlabel(selected_hist)
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("This column has no valid values to plot.")
        else:
            st.info("No numerical columns available for histograms.")

        # Boxplots
        st.subheader("2. Outlier Exploration (Boxplot)")

        if numeric_columns:
            selected_box = st.selectbox(
                "Select a column for the boxplot",
                numeric_columns,
                key="box_column"
            )

            box_data = cleaned_df[selected_box].dropna()

            if not box_data.empty:
                fig, ax = plt.subplots(figsize=(9, 3))
                sns.boxplot(x=box_data, ax=ax)
                ax.set_title(f"Boxplot of {selected_box}")
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("This column has no valid values to plot.")

        # Categorical bar chart
        st.subheader("3. Categorical Data Distribution")

        if categorical_columns:
            selected_cat = st.selectbox(
                "Select a categorical column for the bar chart",
                categorical_columns,
                key="bar_column"
            )

            category_counts = cleaned_df[selected_cat].value_counts().head(15)

            if not category_counts.empty:
                fig, ax = plt.subplots(figsize=(9, 4))
                sns.barplot(
                    x=category_counts.index.astype(str),
                    y=category_counts.values,
                    ax=ax
                )
                ax.set_title(f"Distribution of {selected_cat}")
                ax.set_xlabel(selected_cat)
                ax.set_ylabel("Frequency")
                plt.xticks(rotation=45, ha="right")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("This column has no categories to display.")
        else:
            st.info("No categorical columns available for bar charts.")

        # Correlation heatmap
        st.subheader("4. Correlation Heatmap")

        if len(numeric_columns) >= 2:
            correlation = cleaned_df[numeric_columns].corr()

            if not correlation.empty:
                fig, ax = plt.subplots(figsize=(9, 6))
                sns.heatmap(
                    correlation,
                    annot=True,
                    cmap="coolwarm",
                    fmt=".2f",
                    vmin=-1,
                    vmax=1,
                    ax=ax
                )
                ax.set_title("Numerical Feature Correlation")
                st.pyplot(fig)
                plt.close(fig)
        else:
            st.info(
                "At least two numerical columns are required "
                "for a correlation heatmap."
            )

        # Scatter plot
        st.subheader("5. Relationship Between Variables")

        if len(numeric_columns) >= 2:
            scatter_col1, scatter_col2 = st.columns(2)

            with scatter_col1:
                x_column = st.selectbox(
                    "Select X-axis",
                    numeric_columns,
                    key="scatter_x"
                )

            y_options = [
                column for column in numeric_columns
                if column != x_column
            ]

            with scatter_col2:
                y_column = st.selectbox(
                    "Select Y-axis",
                    y_options,
                    key="scatter_y"
                )

            scatter_data = cleaned_df[[x_column, y_column]].dropna()

            if not scatter_data.empty:
                fig, ax = plt.subplots(figsize=(9, 5))
                sns.scatterplot(
                    data=scatter_data,
                    x=x_column,
                    y=y_column,
                    ax=ax
                )
                ax.set_title(f"{x_column} vs {y_column}")
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("There are no valid paired values for this scatter plot.")
        else:
            st.info(
                "At least two numerical columns are required "
                "for a scatter plot."
            )

    # --------------------------------------------------
    # 7. DOWNLOAD CLEANED CSV
    # --------------------------------------------------

    st.header("7. Download Cleaned Dataset")

    cleaned_csv = cleaned_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Cleaned CSV",
        data=cleaned_csv,
        file_name="cleaned_dataset.csv",
        mime="text/csv"
    )

    # --------------------------------------------------
    # 8. DOWNLOAD EDA REPORT
    # --------------------------------------------------

    st.header("8. Download EDA Report")

    describe_text = (
        cleaned_df.describe(include="all").to_string()
        if not cleaned_df.empty
        else "No rows available for descriptive statistics."
    )

    missing_by_column = cleaned_df.isna().sum().to_string()

    cleaning_report_text = (
        pd.DataFrame(cleaning_report).to_string(index=False)
        if cleaning_report
        else "No missing-value cleaning operations were required."
    )

    eda_report = f"""
CSV DATA EXPLORER - EDA REPORT
========================================

DATASET OVERVIEW
Original rows: {original_df.shape[0]}
Original columns: {original_df.shape[1]}
Rows after cleaning: {cleaned_df.shape[0]}
Columns after cleaning: {cleaned_df.shape[1]}

CLEANING SUMMARY
Duplicates removed: {duplicates_removed}
Empty columns removed: {len(empty_columns)}
Empty columns: {empty_columns if empty_columns else "None"}
Missing values before imputation: {missing_before}
Missing values after cleaning: {missing_after}
Rows removed by missing-value rules: {rows_removed_by_cleaning}
Numerical cleaning method: {numeric_method}
Categorical cleaning method: {categorical_method}

CLEANING DETAILS
{cleaning_report_text}

SUMMARY STATISTICS
{describe_text}

MISSING VALUES BY COLUMN
{missing_by_column}

========================================
END OF REPORT
"""

    st.download_button(
        label="Download EDA Report (TXT)",
        data=eda_report,
        file_name="EDA_Report.txt",
        mime="text/plain"
    )

except pd.errors.EmptyDataError:
    st.error("The uploaded CSV file is empty or has no readable columns.")

except UnicodeDecodeError:
    st.error(
        "Unable to read this file using UTF-8. "
        "Please save the CSV with UTF-8 encoding and upload it again."
    )

except Exception as error:
    st.error(f"An error occurred while processing the CSV: {error}")

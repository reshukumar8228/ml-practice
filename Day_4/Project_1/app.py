
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="CSV Data Explorer",
    page_icon="📊",
    layout="wide"
)

st.title("📊 CSV Data Explorer & Auto-EDA")

st.write(
    "Upload your CSV file to explore, clean, "
    "and analyze your dataset automatically."
)

# -------------------------------
# CSV FILE UPLOAD
# -------------------------------

uploaded_file = st.file_uploader(
    "Upload your CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        st.success("CSV uploaded successfully!")

        # Keep original dataset
        original_df = df.copy()

        # -------------------------------
        # DATASET OVERVIEW
        # -------------------------------

        st.header("1. Dataset Overview")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Rows", df.shape[0])

        with col2:
            st.metric("Total Columns", df.shape[1])

        with col3:
            st.metric(
                "Duplicate Rows",
                df.duplicated().sum()
            )

        # -------------------------------
        # DATASET PREVIEW
        # -------------------------------

        st.header("2. Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        # -------------------------------
        # DATASET INFORMATION
        # -------------------------------

        st.header("3. Dataset Information")

        info_df = pd.DataFrame({
            "Column Name": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isnull().sum().values,
            "Unique Values": df.nunique().values
        })

        st.dataframe(
            info_df,
            use_container_width=True
        )

        # -------------------------------
        # AUTOMATIC DATA CLEANING
        # -------------------------------

        st.header("4. Automatic Data Cleaning")

        cleaned_df = df.copy()

        # Clean column names
        cleaned_df.columns = (
            cleaned_df.columns.astype(str).str.strip()
        )

        # Remove duplicate rows
        duplicates_removed = cleaned_df.duplicated().sum()

        cleaned_df = cleaned_df.drop_duplicates()

        # Count missing values before cleaning
        missing_before = cleaned_df.isnull().sum().sum()

        numeric_cols = cleaned_df.select_dtypes(
            include=np.number
        ).columns

        categorical_cols = cleaned_df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns

        cleaning_report = []

        # Fill numerical missing values with median
        for col in numeric_cols:

            missing_count = cleaned_df[col].isnull().sum()

            if missing_count > 0:

                median_value = cleaned_df[col].median()

                cleaned_df[col] = cleaned_df[col].fillna(
                    median_value
                )

                cleaning_report.append({
                    "Column": col,
                    "Method": "Median Imputation",
                    "Values Filled": missing_count
                })

        # Fill categorical missing values with mode
        for col in categorical_cols:

            missing_count = cleaned_df[col].isnull().sum()

            if missing_count > 0:

                mode_value = cleaned_df[col].mode()

                if not mode_value.empty:

                    cleaned_df[col] = cleaned_df[col].fillna(
                        mode_value.iloc[0]
                    )

                    cleaning_report.append({
                        "Column": col,
                        "Method": "Mode Imputation",
                        "Values Filled": missing_count
                    })

        missing_after = cleaned_df.isnull().sum().sum()

        # -------------------------------
        # CLEANING RESULTS
        # -------------------------------

        st.subheader("Cleaning Summary")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Missing Before",
                int(missing_before)
            )

        with col2:
            st.metric(
                "Missing After",
                int(missing_after)
            )

        with col3:
            st.metric(
                "Duplicates Removed",
                int(duplicates_removed)
            )

        if cleaning_report:

            st.subheader("Cleaning Report")

            report_df = pd.DataFrame(cleaning_report)

            st.dataframe(
                report_df,
                use_container_width=True
            )

        else:
            st.info("No missing values required imputation.")

        # -------------------------------
        # CLEANED DATASET
        # -------------------------------

        st.subheader("Cleaned Dataset Preview")

        st.dataframe(
            cleaned_df.head(10),
            use_container_width=True
        )

        # -------------------------------
        # DOWNLOAD CLEANED DATASET
        # -------------------------------

        csv_data = cleaned_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Cleaned CSV",
            data=csv_data,
            file_name="cleaned_dataset.csv",
            mime="text/csv"
        )

        # -------------------------------
        # SUMMARY STATISTICS
        # -------------------------------

        st.header("5. Summary Statistics")

        numeric_columns = cleaned_df.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_columns = cleaned_df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        # NUMERICAL STATISTICS

        st.subheader("Numerical Analysis")

        if numeric_columns:

            numerical_stats = []

            for col in numeric_columns:

                series = cleaned_df[col].dropna()
                modes = series.mode()

                numerical_stats.append({
                    "Column": col,
                    "Count": series.count(),
                    "Mean": round(series.mean(), 2),
                    "Median": round(series.median(), 2),
                    "Mode": modes.iloc[0] if not modes.empty else None,
                    "Std Dev": round(series.std(), 2),
                    "Variance": round(series.var(), 2),
                    "Minimum": series.min(),
                    "25%": series.quantile(0.25),
                    "50%": series.quantile(0.50),
                    "75%": series.quantile(0.75),
                    "Maximum": series.max()
                })

            stats_df = pd.DataFrame(numerical_stats)

            st.dataframe(
                stats_df,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.info("No numerical columns found.")

        # CATEGORICAL STATISTICS

        st.subheader("Categorical Analysis")

        if categorical_columns:

            categorical_stats = []

            for col in categorical_columns:

                series = cleaned_df[col].dropna()

                modes = series.mode()

                categorical_stats.append({
                    "Column": col,
                    "Count": series.count(),
                    "Unique Values": series.nunique(),
                    "Most Frequent": (
                        modes.iloc[0] if not modes.empty else None
                    ),
                    "Frequency": (
                        series.value_counts().iloc[0]
                        if not series.empty else 0
                    )
                })

            cat_stats_df = pd.DataFrame(categorical_stats)

            st.dataframe(
                cat_stats_df,
                use_container_width=True,
                hide_index=True
            )

            # CATEGORY FREQUENCY DISTRIBUTION

            st.subheader("Category Frequency Distribution")

            selected_column = st.selectbox(
                "Select a categorical column",
                categorical_columns,
                key="category_stats"
            )

            frequency_df = (
                cleaned_df[selected_column]
                .value_counts()
                .reset_index()
            )

            frequency_df.columns = [
                "Category",
                "Frequency"
            ]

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
            st.info("No categorical columns found.")

        
        # -------------------------------
        # AUTOMATIC DATA VISUALIZATION
        # -------------------------------

        st.header("6. Automatic Data Visualization")

        numeric_columns = cleaned_df.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_columns = cleaned_df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        # 1. HISTOGRAMS

        st.subheader("1. Numerical Data Distribution")

        if numeric_columns:

            selected_hist = st.selectbox(
                "Select column for Histogram",
                numeric_columns,
                key="hist_column"
            )

            fig, ax = plt.subplots(figsize=(9, 4))

            sns.histplot(
                data=cleaned_df,
                x=selected_hist,
                kde=True,
                ax=ax
            )

            ax.set_title(f"Distribution of {selected_hist}")

            st.pyplot(fig)
            plt.close(fig)

        else:
            st.info("No numerical columns available.")

        # 2. BOXPLOTS

        st.subheader("2. Outlier Detection (Boxplot)")

        if numeric_columns:

            selected_box = st.selectbox(
                "Select column for Boxplot",
                numeric_columns,
                key="box_column"
            )

            fig, ax = plt.subplots(figsize=(9, 3))

            sns.boxplot(
                data=cleaned_df,
                x=selected_box,
                ax=ax
            )

            ax.set_title(f"Boxplot of {selected_box}")

            st.pyplot(fig)
            plt.close(fig)

        # 3. CATEGORICAL BAR CHARTS

        st.subheader("3. Categorical Data Distribution")

        if categorical_columns:

            selected_cat = st.selectbox(
                "Select categorical column",
                categorical_columns,
                key="bar_column"
            )

            category_counts = (
                cleaned_df[selected_cat]
                .value_counts()
                .head(15)
            )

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
            st.info("No categorical columns available.")

        # 4. CORRELATION HEATMAP

        st.subheader("4. Correlation Heatmap")

        if len(numeric_columns) >= 2:

            correlation = cleaned_df[
                numeric_columns
            ].corr()

            fig, ax = plt.subplots(figsize=(9, 6))

            sns.heatmap(
                correlation,
                annot=True,
                cmap="coolwarm",
                fmt=".2f",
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

        # 5. SCATTER PLOT

        st.subheader("5. Relationship Between Variables")

        if len(numeric_columns) >= 2:

            col1, col2 = st.columns(2)

            with col1:
                x_column = st.selectbox(
                    "Select X-axis",
                    numeric_columns,
                    key="scatter_x"
                )

            with col2:
                y_options = [
                    col for col in numeric_columns
                    if col != x_column
                ]

                y_column = st.selectbox(
                    "Select Y-axis",
                    y_options,
                    key="scatter_y"
                )

            fig, ax = plt.subplots(figsize=(9, 5))

            sns.scatterplot(
                data=cleaned_df,
                x=x_column,
                y=y_column,
                ax=ax
            )

            ax.set_title(
                f"{x_column} vs {y_column}"
            )

            st.pyplot(fig)
            plt.close(fig)

        else:
            st.info(
                "At least two numerical columns are required "
                "for a scatter plot."
            )

    except Exception as e:

        st.error(f"Error processing CSV: {e}")

else:

    st.info("Please upload a CSV file to get started.")

import plotly.express as px
import streamlit as st


class Dashboard:

    def __init__(self, df):
        self.df = df

    def show(self):
        self.kpi_cards()

        st.divider()

        self.filters()

        st.divider()

        self.churn_distribution()
        self.gender_distribution()
        self.contract_distribution()
        self.payment_distribution()
        self.internet_distribution()
        self.tenure_distribution()
        self.monthly_charges()
        self.correlation_heatmap()
        self.customer_segments()
        self.revenue_analysis()
        self.business_insights()

    def kpi_cards(self):

        total = len(self.df)

        churn = len(self.df[self.df["Churn"] == "Yes"])

        active = total - churn

        churn_rate = round((churn / total) * 100, 2)

        avg_charge = round(
            self.df["MonthlyCharges"].mean(),
            2
        )

        c1, c2, c3, c4, c5 = st.columns(5)

        c1.metric("Customers", total)

        c2.metric("Active", active)

        c3.metric("Churn", churn)

        c4.metric("Churn Rate", f"{churn_rate}%")

        c5.metric("Avg Charges", f"${avg_charge}")

    def filters(self):

        st.subheader("Dashboard Filters")

        c1, c2, c3 = st.columns(3)

        with c1:
            gender = st.multiselect(
                "Gender",
                self.df["gender"].unique(),
                default=self.df["gender"].unique()
            )

        with c2:
            contract = st.multiselect(
                "Contract",
                self.df["Contract"].unique(),
                default=self.df["Contract"].unique()
            )

        with c3:
            internet = st.multiselect(
                "Internet Service",
                self.df["InternetService"].unique(),
                default=self.df["InternetService"].unique()
            )

        self.df = self.df[
            self.df["gender"].isin(gender) &
            self.df["Contract"].isin(contract) &
            self.df["InternetService"].isin(internet)
        ]

    def churn_distribution(self):

        st.subheader("Customer Churn Distribution")

        churn = self.df["Churn"].value_counts().reset_index()

        churn.columns = ["Churn", "Customers"]

        fig = px.pie(
            churn,
            names="Churn",
            values="Customers",
            hole=0.45,
            title="Customer Churn"
        )

        st.plotly_chart(fig, use_container_width=True)

    def gender_distribution(self):

        st.subheader("Gender Distribution")

        fig = px.histogram(
            self.df,
            x="gender",
            color="Churn",
            barmode="group",
            title="Gender vs Churn"
        )

        st.plotly_chart(fig, use_container_width=True)

    def contract_distribution(self):

        st.subheader("Contract Type")

        fig = px.histogram(
            self.df,
            x="Contract",
            color="Churn",
            barmode="group",
            title="Contract Type vs Churn"
        )

        st.plotly_chart(fig, use_container_width=True)

    def payment_distribution(self):

        st.subheader("Payment Method")

        fig = px.histogram(
            self.df,
            x="PaymentMethod",
            color="Churn",
            title="Payment Method vs Churn"
        )

        st.plotly_chart(fig, use_container_width=True)

    def internet_distribution(self):

        st.subheader("Internet Service")

        fig = px.histogram(
            self.df,
            x="InternetService",
            color="Churn",
            title="Internet Service vs Churn"
        )

        st.plotly_chart(fig, use_container_width=True)

    def tenure_distribution(self):

        st.subheader("Tenure Distribution")

        fig = px.histogram(
            self.df,
            x="tenure",
            nbins=30,
            color="Churn",
            title="Tenure Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    def monthly_charges(self):

        st.subheader("Monthly Charges")

        fig = px.box(
            self.df,
            x="Churn",
            y="MonthlyCharges",
            color="Churn",
            title="Monthly Charges by Churn"
        )

        st.plotly_chart(fig, use_container_width=True)

    def correlation_heatmap(self):

        st.subheader("Correlation Heatmap")

        temp = self.df.copy()

        temp["Churn"] = temp["Churn"].map({
            "No": 0,
            "Yes": 1
        })

        numeric = temp.select_dtypes(include="number")

        corr = numeric.corr()

        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            title="Correlation Heatmap"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    def customer_segments(self):

        st.subheader("Customer Segments")

        segment = (
            self.df.groupby("Contract")
            .size()
            .reset_index(name="Customers")
        )

        fig = px.treemap(
            segment,
            path=["Contract"],
            values="Customers",
            title="Customer Segmentation"
        )

        st.plotly_chart(fig, use_container_width=True)

    def revenue_analysis(self):

        st.subheader("Revenue Analysis")

        revenue = (
            self.df.groupby("Contract")["MonthlyCharges"]
            .sum()
            .reset_index()
        )

        fig = px.bar(
            revenue,
            x="Contract",
            y="MonthlyCharges",
            title="Revenue by Contract"
        )

        st.plotly_chart(fig, use_container_width=True)

    def business_insights(self):

        st.subheader("📌 Business Insights")

        churn_rate = (
            self.df["Churn"]
            .value_counts(normalize=True)["Yes"] * 100
        )

        highest_contract = (
            self.df[self.df["Churn"] == "Yes"]["Contract"]
            .mode()[0]
        )

        avg_charge = round(
            self.df[self.df["Churn"] == "Yes"]["MonthlyCharges"].mean(),
            2
        )

        st.info(f"Overall Churn Rate : {churn_rate:.2f}%")

        st.success(
            f"Most churned customers have '{highest_contract}' contracts."
        )

        st.warning(
            f"Average Monthly Charges of churned customers : ${avg_charge}"
        )
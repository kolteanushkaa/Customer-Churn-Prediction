class RecommendationEngine:

    @staticmethod
    def generate(customer):

        recommendations = []

        if customer["Contract"] == 0:

            recommendations.append(
                "Offer a yearly contract with discounts."
            )

        if customer["tenure"] < 12:

            recommendations.append(
                "Enroll customer in a loyalty program."
            )

        if customer["MonthlyCharges"] > 80:

            recommendations.append(
                "Provide a personalized pricing offer."
            )

        if customer["InternetService"] == 1:

            recommendations.append(
                "Review internet service quality."
            )

        if len(recommendations) == 0:

            recommendations.append(
                "Customer appears stable. Continue regular engagement."
            )

        return recommendations
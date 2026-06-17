import numpy as np
from typing import Dict, Any

class InventoryOptimizer:
    """
    Enterprise supply chain logic to calculate safety stock, reorder points, 
    and economic order quantities, mimicking SAP ERP logic.
    """
    
    def __init__(self, service_level: float = 0.95, lead_time_weeks: float = 2.0, 
                 setup_cost: float = 100.0, holding_cost_pct: float = 0.20, default_unit_price: float = 15.0):
        """
        Parameters:
        - service_level: Cycle service level (90%, 95%, 99%).
        - lead_time_weeks: Replenishment lead time in weeks.
        - setup_cost: Fixed ordering cost per transaction ($).
        - holding_cost_pct: Annual holding cost rate as a percentage of unit price.
        - default_unit_price: Default unit price of product ($).
        """
        self.service_level = service_level
        self.lead_time_weeks = lead_time_weeks
        self.setup_cost = setup_cost
        self.holding_cost_pct = holding_cost_pct
        self.default_unit_price = default_unit_price
        
        # Service level factor (Z-score mapping)
        self.z_score = self._get_z_score(service_level)

    def _get_z_score(self, service_level: float) -> float:
        """
        Map target service level to standard normal Z-score.
        """
        z_mapping = {
            0.80: 0.84,
            0.85: 1.04,
            0.90: 1.28,
            0.95: 1.645,  # Standard default
            0.98: 2.05,
            0.99: 2.33
        }
        # Find closest service level or default to 95%
        return z_mapping.get(service_level, 1.645)

    def calculate_safety_stock(self, demand_std: float) -> float:
        """
        Formula: Safety Stock = Z * std_dev(Demand) * sqrt(Lead_Time)
        Protects against stockouts due to demand volatility during replenishment lead time.
        """
        return float(self.z_score * demand_std * np.sqrt(self.lead_time_weeks))

    def calculate_reorder_point(self, average_weekly_demand: float, safety_stock: float) -> float:
        """
        Formula: Reorder Point (ROP) = (Average Weekly Demand * Lead Time) + Safety Stock
        Trigger an order when inventory falls to or below this level.
        """
        lead_time_demand = average_weekly_demand * self.lead_time_weeks
        return float(lead_time_demand + safety_stock)

    def calculate_eoq(self, average_weekly_demand: float, unit_price: float = None) -> float:
        """
        Formula: Economic Order Quantity (EOQ) = sqrt( (2 * D * S) / H )
        Where:
        - D = Annual demand (weekly demand * 52)
        - S = Setup/ordering cost per order
        - H = Annual holding cost per unit (unit_price * holding_cost_pct)
        Balances inventory carrying costs against ordering setup costs.
        """
        price = unit_price or self.default_unit_price
        annual_demand = average_weekly_demand * 52
        annual_holding_cost_per_unit = max(price * self.holding_cost_pct, 0.50) # Floor holding cost at $0.50
        
        eoq = np.sqrt((2 * annual_demand * self.setup_cost) / annual_holding_cost_per_unit)
        return float(np.round(eoq))

    def generate_recommendations(self, current_stock: float, predicted_weekly_demand: float, 
                                   demand_std: float, unit_price: float = None) -> Dict[str, Any]:
        """
        Generate inventory replenishment recommendation.
        - Calculates Safety Stock, ROP, EOQ.
        - Checks if stock is below ROP.
        - Returns a detailed dictionary of inventory indicators.
        """
        price = unit_price or self.default_unit_price
        safety_stock = self.calculate_safety_stock(demand_std)
        reorder_point = self.calculate_reorder_point(predicted_weekly_demand, safety_stock)
        eoq = self.calculate_eoq(predicted_weekly_demand, price)
        
        # Reorder decision logic
        reorder_required = current_stock <= reorder_point
        recommended_order_quantity = eoq if reorder_required else 0.0
        
        # Calculate stockout risk
        # Simple distance to stockout relative to safety stock
        days_of_coverage = (current_stock / (predicted_weekly_demand / 7.0)) if predicted_weekly_demand > 0 else 999.0
        
        status = "HEALTHY"
        if reorder_required:
            status = "CRITICAL - RESTOCK REQUIRED"
        elif current_stock < safety_stock:
            status = "WARNING - BELOW SAFETY STOCK"
            
        return {
            "current_stock": current_stock,
            "predicted_weekly_demand": float(np.round(predicted_weekly_demand, 2)),
            "safety_stock": float(np.round(safety_stock, 2)),
            "reorder_point": float(np.round(reorder_point, 2)),
            "eoq": float(eoq),
            "status": status,
            "reorder_required": reorder_required,
            "recommended_order_quantity": float(recommended_order_quantity),
            "days_of_coverage": float(np.round(days_of_coverage, 1)),
            "holding_cost_annual": float(np.round(eoq * (price * self.holding_cost_pct) / 2.0, 2)) # Average holding cost
        }

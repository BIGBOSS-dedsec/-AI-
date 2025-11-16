import datetime
import random
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from typing import Dict, List, Tuple, Optional, Any
import json
from fastapi import FastAPI, HTTPException
import uvicorn
from pydantic import BaseModel

# 模拟银行核心数据存储
class BankDatabase:
    def __init__(self):
        # 用户数据
        self.users = {}
        # 账户数据
        self.accounts = {}
        # 交易记录
        self.transactions = []
        # 当前利率配置
        self.interest_rates = {
            "saving": 0.015,        # 活期存款
            "fixed_3m": 0.018,      # 3个月定期
            "fixed_6m": 0.021,      # 6个月定期
            "fixed_1y": 0.025,      # 1年定期
            "fixed_2y": 0.028,      # 2年定期
            "fixed_3y": 0.030       # 3年定期
        }
        # 市场指标
        self.market_indicators = {
            "inflation_rate": 0.023,
            "interbank_rate": 0.012,
            "market_liquidity": 0.7,  # 0-1, 1表示流动性充足
            "competitor_rates": {}
        }

    def get_user(self, user_id: str) -> Optional[Dict]:
        return self.users.get(user_id)
    
    def get_account(self, account_id: str) -> Optional[Dict]:
        return self.accounts.get(account_id)
    
    def update_interest_rates(self, new_rates: Dict):
        self.interest_rates.update(new_rates)
        return self.interest_rates
    
    def add_transaction(self, transaction: Dict):
        self.transactions.append(transaction)
    
    def update_market_indicators(self, indicators: Dict):
        self.market_indicators.update(indicators)

# 用户分群与行为分析
class UserAnalytics:
    def __init__(self, db: BankDatabase):
        self.db = db
        self.user_segments = {
            "saver": "储蓄型",
            "spender": "消费型",
            "investor": "投资型",
            "balanced": "平衡型"
        }
    
    def segment_user(self, user_id: str) -> Tuple[str, str]:
        """对用户进行分群"""
        user = self.db.get_user(user_id)
        if not user:
            return None, "用户不存在"
            
        account = self.db.get_account(user.get("main_account"))
        if not account:
            return None, "账户信息不存在"
            
        # 基于用户行为特征进行分群
        balance_trend = self._calculate_balance_trend(account["account_id"])
        transaction_freq = self._calculate_transaction_frequency(user_id)
        saving_ratio = self._calculate_saving_ratio(user_id)
        
        # 简单分群逻辑，实际应用中可使用更复杂的机器学习模型
        if saving_ratio > 0.6 and transaction_freq < 10:
            return "saver", self.user_segments["saver"]
        elif saving_ratio < 0.3 and transaction_freq > 20:
            return "spender", self.user_segments["spender"]
        elif account.get("investment_balance", 0) > account["balance"] * 0.5:
            return "investor", self.user_segments["investor"]
        else:
            return "balanced", self.user_segments["balanced"]
    
    def _calculate_balance_trend(self, account_id: str) -> float:
        """计算账户余额趋势"""
        # 简化实现，实际应基于历史数据计算
        return random.uniform(-0.1, 0.2)
    
    def _calculate_transaction_frequency(self, user_id: str) -> int:
        """计算交易频率"""
        user_transactions = [t for t in self.db.transactions if t["user_id"] == user_id]
        return len(user_transactions)
    
    def _calculate_saving_ratio(self, user_id: str) -> float:
        """计算储蓄比例"""
        # 简化实现
        return random.uniform(0.2, 0.8)

# 利率动态优化引擎
class InterestRateOptimizer:
    def __init__(self, db: BankDatabase, analytics: UserAnalytics):
        self.db = db
        self.analytics = analytics
        self.base_sensitivity = {
            "saver": 0.8,        # 对利率敏感
            "spender": 0.3,      # 对利率不太敏感
            "investor": 0.6,     # 中等敏感
            "balanced": 0.5      # 中等敏感
        }
    
    def optimize_rates(self) -> Tuple[Dict, str]:
        """基于市场情况和用户特征优化利率"""
        market = self.db.market_indicators
        current_rates = self.db.interest_rates
        new_rates = current_rates.copy()
        
        # 基于市场流动性调整
        liquidity_factor = 1 + (0.5 - market["market_liquidity"]) * 0.2
        
        # 基于通胀率调整
        inflation_factor = 1 + (market["inflation_rate"] - 0.02) * 5
        
        # 综合调整因子
        base_factor = liquidity_factor * inflation_factor
        
        # 对不同类型存款应用不同调整
        new_rates["saving"] = current_rates["saving"] * base_factor
        
        # 定期存款调整考虑期限因素
        for term in ["fixed_3m", "fixed_6m", "fixed_1y", "fixed_2y", "fixed_3y"]:
            term_length = int(term.split("_")[1][0]) if "m" not in term else int(term.split("_")[1][0])/12
            term_factor = 1 + (term_length * 0.1)
            new_rates[term] = current_rates[term] * base_factor * term_factor
        
        # 确保利率在合理范围内
        for key in new_rates:
            new_rates[key] = max(0.005, min(new_rates[key], 0.1))
            new_rates[key] = round(new_rates[key], 4)
        
        # 更新数据库
        self.db.update_interest_rates(new_rates)
        
        # 生成解释
        explanation = f"利率调整基于市场流动性({market['market_liquidity']})和通胀率({market['inflation_rate']})。"
        explanation += f"活期存款利率调整为{new_rates['saving']*100}%，长期定期存款获得更高利率以鼓励长期储蓄。"
        
        return new_rates, explanation
    
    def get_personalized_rate(self, user_id: str, product_type: str) -> Tuple[float, str]:
        """为特定用户提供个性化利率"""
        segment, _ = self.analytics.segment_user(user_id)
        if not segment:
            return self.db.interest_rates.get(product_type, 0), "使用标准利率，无法识别用户类型"
        
        base_rate = self.db.interest_rates.get(product_type, 0)
        user = self.db.get_user(user_id)
        
        # 基于用户忠诚度调整
        loyalty_factor = 1 + (min(user.get("tenure", 0), 5) / 10)  # 最多5年忠诚度加成
        
        # 基于用户分群的敏感度调整
        sensitivity = self.base_sensitivity[segment]
        personalized_rate = base_rate * (1 + sensitivity * 0.1) * loyalty_factor
        
        # 限制最高利率
        max_rate = base_rate * 1.3
        personalized_rate = min(personalized_rate, max_rate)
        personalized_rate = round(personalized_rate, 4)
        
        # 生成解释
        explanation = f"您的个性化{product_type}利率为{personalized_rate*100}%。"
        explanation += f"基于您的{self.analytics.user_segments[segment]}特征(+{sensitivity*10}%)"
        explanation += f"和{user.get('tenure', 0)}年的忠诚度(+{min(user.get('tenure', 0),5)*10}%)。"
        
        return personalized_rate, explanation

# 智能推荐引擎
class SmartRecommender:
    def __init__(self, db: BankDatabase, analytics: UserAnalytics):
        self.db = db
        self.analytics = analytics
    
    def recommend_products(self, user_id: str) -> Tuple[List[Dict], str]:
        """为用户推荐合适的金融产品"""
        segment, segment_name = self.analytics.segment_user(user_id)
        if not segment:
            return [], "无法获取用户信息"
            
        user = self.db.get_user(user_id)
        account = self.db.get_account(user.get("main_account"))
        if not account:
            return [], "无法获取账户信息"
            
        recommendations = []
        balance = account["balance"]
        
        # 基于用户分群推荐不同产品
        if segment == "saver":
            # 为储蓄型用户推荐高利率定期产品
            sorted_fixed = sorted(
                [k for k in self.db.interest_rates if k.startswith("fixed")],
                key=lambda x: self.db.interest_rates[x],
                reverse=True
            )
            for product in sorted_fixed[:2]:
                recommendations.append({
                    "product": product,
                    "rate": self.db.interest_rates[product],
                    "min_amount": 1000,
                    "term": product.split("_")[1]
                })
                
        elif segment == "spender":
            # 为消费型用户推荐灵活的理财产品和信用卡
            recommendations.append({
                "product": "flexible_wealth",
                "rate": 0.023,
                "min_amount": 500,
                "liquidity": "T+1"
            })
            recommendations.append({
                "product": "cash_back_card",
                "feature": "消费返现2%",
                "annual_fee": "首年免费"
            })
            
        elif segment == "investor":
            # 为投资型用户推荐多元化投资产品
            recommendations.append({
                "product": "fund_bundle",
                "expected_rate": "4-7%",
                "risk_level": "中高",
                "allocation": "股票60%，债券30%，现金10%"
            })
            recommendations.append({
                "product": "fixed_1y",
                "rate": self.db.interest_rates["fixed_1y"],
                "purpose": "作为投资组合的稳健部分"
            })
            
        else:  # balanced
            # 为平衡型用户推荐均衡产品
            recommendations.append({
                "product": "balanced_wealth",
                "expected_rate": "3-5%",
                "risk_level": "中",
                "liquidity": "部分灵活"
            })
            recommendations.append({
                "product": "fixed_6m",
                "rate": self.db.interest_rates["fixed_6m"],
                "term": "6个月"
            })
        
        # 解释推荐原因
        explanation = f"基于您的{segment_name}特征，我们推荐以下产品：\n"
        explanation += "1. " + recommendations[0]["product"] + " - 适合您的资金使用习惯\n"
        explanation += "2. " + recommendations[1]["product"] + " - 帮助您实现财务目标"
        
        return recommendations, explanation

# 智能客服
class SmartCustomerService:
    def __init__(self, db: BankDatabase):
        self.db = db
        self.common_queries = {
            "利率": "当前基准利率：\n活期: {saving}%\n3个月定期: {fixed_3m}%\n6个月定期: {fixed_6m}%\n1年定期: {fixed_1y}%\n2年定期: {fixed_2y}%\n3年定期: {fixed_3y}%",
            "转账限额": "单笔转账限额：5万元，单日累计限额：20万元。您可以在APP内申请提高限额。",
            "账单查询": "您可以在APP首页点击'我的账单'查看所有交易记录和账单详情。",
            "挂失": "如遇卡片丢失，请立即拨打客服热线400-888-8888进行挂失，或在APP内'安全中心'操作。"
        }
    
    def respond(self, user_id: str, query: str) -> str:
        """处理用户查询并生成自然语言回复"""
        query = query.lower()
        
        # 检查常见问题
        for key, response in self.common_queries.items():
            if key in query:
                if key == "利率":
                    rates = self.db.interest_rates
                    return response.format(
                        saving=rates["saving"]*100,
                        fixed_3m=rates["fixed_3m"]*100,
                        fixed_6m=rates["fixed_6m"]*100,
                        fixed_1y=rates["fixed_1y"]*100,
                        fixed_2y=rates["fixed_2y"]*100,
                        fixed_3y=rates["fixed_3y"]*100
                    )
                return response
        
        # 处理账户相关查询
        if "余额" in query:
            user = self.db.get_user(user_id)
            if user:
                account = self.db.get_account(user.get("main_account"))
                if account:
                    return f"您当前的账户余额为：{account['balance']}元。"
            return "无法查询到您的账户信息，请确保已登录。"
            
        # 处理个性化问题
        if "我的利率" in query:
            optimizer = InterestRateOptimizer(self.db, UserAnalytics(self.db))
            for product in ["saving", "fixed_1y"]:
                if product in query or ("活期" in query and product == "saving") or ("一年" in query and product == "fixed_1y"):
                    rate, explanation = optimizer.get_personalized_rate(user_id, product)
                    return explanation
            return "请指明您想查询的具体存款类型，如活期或一年定期。"
        
        # 无法识别的问题
        return f"您问的是关于'{query}'的问题吗？我正在学习更多知识，也可以帮您转接人工客服进一步咨询。"

# API接口定义
app = FastAPI(title="智能金融服务系统")
db = BankDatabase()
analytics = UserAnalytics(db)
rate_optimizer = InterestRateOptimizer(db, analytics)
recommender = SmartRecommender(db, analytics)
customer_service = SmartCustomerService(db)

# 数据模型
class User(BaseModel):
    user_id: str
    name: str
    age: int
    income: float
    tenure: float  # 客户年限
    main_account: str

class Account(BaseModel):
    account_id: str
    user_id: str
    balance: float
    investment_balance: float = 0.0

class Transaction(BaseModel):
    transaction_id: str
    user_id: str
    account_id: str
    amount: float
    type: str  # "deposit", "withdrawal", "transfer"
    timestamp: datetime.datetime
    description: str

class Query(BaseModel):
    user_id: str
    question: str

class MarketIndicators(BaseModel):
    inflation_rate: Optional[float] = None
    interbank_rate: Optional[float] = None
    market_liquidity: Optional[float] = None

# API路由
@app.post("/users")
def create_user(user: User):
    db.users[user.user_id] = user.dict()
    return {"message": f"用户 {user.user_id} 创建成功"}

@app.post("/accounts")
def create_account(account: Account):
    db.accounts[account.account_id] = account.dict()
    return {"message": f"账户 {account.account_id} 创建成功"}

@app.post("/transactions")
def add_transaction(transaction: Transaction):
    db.add_transaction(transaction.dict())
    return {"message": f"交易 {transaction.transaction_id} 记录成功"}

@app.put("/market-indicators")
def update_market_indicators(indicators: MarketIndicators):
    db.update_market_indicators(indicators.dict(exclude_none=True))
    return {"message": "市场指标更新成功", "current_indicators": db.market_indicators}

@app.get("/optimize-rates")
def optimize_interest_rates():
    new_rates, explanation = rate_optimizer.optimize_rates()
    return {
        "new_rates": {k: f"{v*100}%" for k, v in new_rates.items()},
        "explanation": explanation
    }

@app.get("/personalized-rate/{user_id}/{product_type}")
def get_personalized_rate(user_id: str, product_type: str):
    rate, explanation = rate_optimizer.get_personalized_rate(user_id, product_type)
    return {
        "user_id": user_id,
        "product_type": product_type,
        "rate": f"{rate*100}%",
        "explanation": explanation
    }

@app.get("/recommendations/{user_id}")
def get_recommendations(user_id: str):
    recommendations, explanation = recommender.recommend_products(user_id)
    return {
        "user_id": user_id,
        "recommendations": recommendations,
        "explanation": explanation
    }

@app.post("/customer-service")
def get_customer_service_response(query: Query):
    response = customer_service.respond(query.user_id, query.question)
    return {
        "user_id": query.user_id,
        "question": query.question,
        "response": response
    }

@app.get("/user-segment/{user_id}")
def get_user_segment(user_id: str):
    segment_code, segment_name = analytics.segment_user(user_id)
    return {
        "user_id": user_id,
        "segment_code": segment_code,
        "segment_name": segment_name
    }

# 示例数据初始化
def init_demo_data():
    # 创建测试用户
    db.users["user_001"] = {
        "user_id": "user_001",
        "name": "张三",
        "age": 35,
        "income": 8000,
        "tenure": 3,
        "main_account": "acc_001"
    }
    
    db.users["user_002"] = {
        "user_id": "user_002",
        "name": "李四",
        "age": 28,
        "income": 5000,
        "tenure": 1,
        "main_account": "acc_002"
    }
    
    # 创建测试账户
    db.accounts["acc_001"] = {
        "account_id": "acc_001",
        "user_id": "user_001",
        "balance": 50000,
        "investment_balance": 30000
    }
    
    db.accounts["acc_002"] = {
        "account_id": "acc_002",
        "user_id": "user_002",
        "balance": 10000,
        "investment_balance": 2000
    }
    
    # 添加测试交易
    db.transactions.append({
        "transaction_id": "tran_001",
        "user_id": "user_002",
        "account_id": "acc_002",
        "amount": -500,
        "type": "withdrawal",
        "timestamp": datetime.datetime.now(),
        "description": "超市购物"
    })

if __name__ == "__main__":
    init_demo_data()
    print("智能金融服务系统启动中...")
    print("访问 http://localhost:8000/docs 查看API文档")
    uvicorn.run(app, host="0.0.0.0", port=8000)
def calculate_savings():
    """
    计算x个月后的存款（含每月支出），每月更新理财收益
    参数说明：
    - 现有存款：初始本金
    - 月收入：每月新增存入的金额
    - 月支出：每月固定支出金额
    - 年化收益率：理财的年利率（如4%输入4）
    - 月数：需要计算的时间周期
    """
    # 获取用户输入（含合法性校验）
    while True:
        try:
            principal = float(input("请输入现有存款（元）："))
            if principal < 0:
                print("存款不能为负数，请重新输入！")
                continue
            break
        except ValueError:
            print("请输入有效的数字！")

    while True:
        try:
            monthly_income = float(input("请输入月收入（元）："))
            if monthly_income < 0:
                print("月收入不能为负数，请重新输入！")
                continue
            break
        except ValueError:
            print("请输入有效的数字！")

    while True:
        try:
            monthly_expense = float(input("请输入月支出（元）："))
            if monthly_expense < 0:
                print("月支出不能为负数，请重新输入！")
                continue
            break
        except ValueError:
            print("请输入有效的数字！")

    while True:
        try:
            annual_rate = float(input("请输入理财年化收益率（如4%请输入4）："))
            if annual_rate < 0:
                print("收益率不能为负数，请重新输入！")
                continue
            break
        except ValueError:
            print("请输入有效的数字！")

    while True:
        try:
            months = int(input("请输入需要计算的月数："))
            if months <= 0:
                print("月数必须为正整数，请重新输入！")
                continue
            break
        except ValueError:
            print("请输入有效的整数！")

    # 计算月化收益率
    monthly_rate = annual_rate / 100 / 12
    current_savings = principal
    total_expense = 0  # 累计总支出
    total_income = 0  # 累计总收入

    # 逐月累加计算（先收支，再算收益）
    print("\n===== 每月存款明细 =====")
    for month in range(1, months + 1):
        # 步骤1：当月收入入账
        current_savings += monthly_income
        total_income += monthly_income

        # 步骤2：当月支出扣除
        current_savings -= monthly_expense
        total_expense += monthly_expense

        # 步骤3：计算当月理财收益（本金≤0时无收益）
        if current_savings > 0:
            monthly_interest = current_savings * monthly_rate
            current_savings += monthly_interest
        else:
            monthly_interest = 0
            print(f"⚠️ 第{month}个月存款≤0，当月无理财收益！")

        # 打印当月明细（保留2位小数）
        print(
            f"第{month}个月：存款 = {current_savings:.2f}元（收入{monthly_income:.2f}元，支出{monthly_expense:.2f}元，收益{monthly_interest:.2f}元）")

    # 输出最终结果汇总
    print("\n===== 最终结果 =====")
    total_interest = current_savings - principal - (total_income - total_expense)  # 总收益=最终存款-初始-净收入
    print(f"初始存款：{principal:.2f}元")
    print(f"{months}个月总收入：{total_income:.2f}元")
    print(f"{months}个月总支出：{total_expense:.2f}元")
    print(f"{months}个月净收支：{total_income - total_expense:.2f}元")
    print(f"总理财收益：{total_interest:.2f}元")
    print(f"{months}个月后总存款：{current_savings:.2f}元")


# 运行程序
if __name__ == "__main__":
    calculate_savings()
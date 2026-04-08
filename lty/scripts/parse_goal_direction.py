import openai
import os


def parse_goal_direction(language_instr):
    """
    解析语言指令并返回目标方向
    
    Args:
        language_instr (str): 语言指令，描述如何到达目标位置
                            例如: "向前走到树那里，向右转，继续走直到找到一辆车"
    
    Returns:
        str: 目标方向，可能的值包括：
             - "front": 前方
             - "back": 后方  
             - "left": 左方
             - "right": 右方
             - "left front": 左前方
             - "right front": 右前方
             - "left back": 左后方
             - "right back": 右后方
    
    Raises:
        ValueError: 当OPENAI_KEY环境变量未设置时
        Exception: 当API调用失败时
    """
    # 检查环境变量
    # if "OPENAI_KEY" not in os.environ:
    #     raise ValueError("OPENAI_KEY环境变量未设置")
    
    #openai_key = os.environ'"OPENAI_KEY"'
    openai_key = "EMPTY"
    openai.api_key = openai_key
    openai.base_url = "http://localhost:11434/v1/"
    
    try:
        prompt = f"""
            你是一个导航助手，专门解析语言指令为方向和目标物体。
            - 只使用四个方向: "front", "back", "left", "right"
            - 类别只在这里选择 CLASS_NAMES = ["trash","bench","billboard","tree","tractor trailer","barrel","fire hydrant","traffic cone"]
            - 输出只包含方向和目标物体，不要解释，不要额外文本
            - 对连续动作按顺序输出，逗号分隔，例如: "front", "trash", "left", "bench"
            - 如果只有一步动作，也要按相同格式输出
            - （重要）输出格式为 方向 物体 方向 物体 必须两两配对，不允许出现方向 方向或物体 物体的输出，如"left", "front"

            示例(”->“左边表示命令示例，右边为解析的命令输出，可以作为解析语言指令的参考模板)：
            Go straight to the trash -> "front", "trash"
            Turn around and walk to the bench -> "back", "bench"
            Turn left and go to the billboard -> "left", "billboard"
            Turn right and proceed to the tree -> "right", "tree"
            Walk forward to the tractor trailer -> "front", "tractor trailer"
            Head straight to the barrel -> "front", "barrel"
            Turn left and move to the fire hydrant -> "left", "fire hydrant"
            Turn right and go to the traffic cone -> "right", "traffic cone"
            Walk ahead to the bench -> "front", "bench"
            Turn around and move to the trash -> "back", "trash"
            Move forward to the trash, turn left, walk until you see a bench, turn right and go to the billboard -> "front", "trash", "left", "bench", "right", "billboard"
            Go straight to the tree, turn left, walk until you find a tractor trailer, turn left again to reach the barrel -> "front", "tree", "left", "tractor trailer", "left", "barrel"
            Turn right, proceed to the fire hydrant, turn right again, walk until you see a traffic cone -> "right", "fire hydrant", "right", "traffic cone"
            Move forward to the bench, turn right, walk until you see a trash, turn left and go to the tree -> "front", "bench", "right", "trash", "left", "tree"
            Go straight to the billboard, turn right, walk until you find a tractor trailer, turn left again to reach the fire hydrant -> "front", "billboard", "right", "tractor trailer", "left", "fire hydrant"
            Turn left, proceed to the barrel, turn left again, walk until you see a traffic cone -> "left", "barrel", "left", "traffic cone"
            Move forward to the traffic cone, turn left, walk until you see a fire hydrant, turn right and go to the barrel -> "front", "traffic cone", "left", "fire hydrant", "right", "barrel"
            Go straight to the tractor trailer, turn right, walk until you find a tree, turn left again to reach the bench -> "front", "tractor trailer", "right", "tree", "left", "bench"
            Turn right, proceed to the trash, turn right again, walk until you see a billboard -> "right", "trash", "right", "billboard"
            Move forward to the fire hydrant, turn left, walk until you see a barrel, turn right and go to the tractor trailer -> "front", "fire hydrant", "left", "barrel", "right", "tractor trailer"
            Go straight to the bench, turn left, walk until you find a traffic cone, turn right again to reach the trash -> "front", "bench", "left", "traffic cone", "right", "trash"
            Turn left, proceed to the tree, turn right again, walk until you see a billboard -> "left", "tree", "right", "billboard"
            Move forward to the barrel, turn right, walk until you see a fire hydrant, turn left and go to the traffic cone -> "front", "barrel", "right", "fire hydrant", "left", "traffic cone"
            Head towards the trash in front of you -> "front", "trash"
            Go back to the bench you came from -> "back", "bench"
            Take a left turn and head towards the billboard -> "left", "billboard"
            Make a right turn and go to the tree -> "right", "tree"
            Head towards the tractor trailer ahead -> "front", "tractor trailer"
            Go back to the barrel you passed by -> "back", "barrel"
            Head to your right hand side and go to the bench -> "right", "bench"
            Turn back, move forward to the tree, turn right, walk until you see a traffic cone -> "back", "tree", "right", "traffic cone"
            Move forward to the tractor trailer -> "front", "tractor trailer"
            Go forward, past the fire hydrant and stop in front of the billboard -> "front", "fire hydrant", "front", "billboard"
            Go forward, past the traffic cone and stop in front of the tree -> "front", "traffic cone", "front", "tree"
            Go forward, past the tree and stop in front of the billboard -> "front", "tree", "front", "billboard"
            Go forward, past the billboard and stop in front of the tree -> "front", "billboard", "front", "tree"
            Go forward, past the tree and stop in front of the traffic cone -> "front", "tree", "front", "traffic cone"
            Walk straight to the billboard, turn right, and proceed until you reach a traffic cone -> "front", "billboard", "right", "traffic cone"
            Go straight ahead to the traffic cone, then turn left and continue to the billboard -> "front", "traffic cone", "left", "billboard"
            Turn left, walk straight to the billboard, then turn left again to reach the trash -> "left", "billboard", "left", "trash"
            Turn right, walk straight to the barrel, turn left and walk to the fire hydrant -> "right", "barrel", "left", "fire hydrant"
            Move forward to the traffic cone, turn right and continue to the billboard -> "front", "traffic cone", "right", "billboard"
            Go forward to the tree -> "front", "tree"
            Walk forward to the tree, then turn right, bypass pedestrians and continue to the bench -> "front", "tree", "right", "bench"
            Turn around, go straight to the billboard -> "back", "billboard"
            Move forward past the bench, turn left and stop at the tree -> "front", "bench", "left", "tree"
            Turn right, go straight past the traffic cone, then turn back to the barrel -> "right", "traffic cone", "back", "barrel"
            Walk straight to the fire hydrant, turn left and proceed to the tractor trailer -> "front", "fire hydrant", "left", "tractor trailer"
            Go forward to the bench, turn right and stop at the traffic cone -> "front", "bench", "right", "traffic cone"
            Turn left, move forward past the billboard and reach the fire hydrant -> "left", "billboard", "front", "fire hydrant"
            Turn left, move forward past the tree and reach the fire hydrant -> "left", "tree", "front", "fire hydrant"
            Turn left, move forward past the fire hydrant and reach the tree -> "left", "fire hydrant", "front", "tree"
            Move forward to the traffic cone, turn left and continue to the trash -> "front", "traffic cone", "left", "trash"
            Turn around, go straight to the barrel, turn right and walk to the tractor trailer -> "back", "barrel", "right", "tractor trailer"
            Go straight past the billboard, turn left and stop at the tree -> "front", "billboard", "left", "tree"
            Turn right, move forward to the fire hydrant, then turn back to the bench -> "right", "fire hydrant", "back", "bench"
            Walk straight to the trash, turn right and proceed to the billboard -> "front", "trash", "right", "billboard"
            Move forward past the tractor trailer, turn left and stop at the barrel -> "front", "tractor trailer", "left", "barrel"
            Go forward to the bench, turn right and stop at the traffic cone -> "front", "bench", "right", "traffic cone"
            Turn left, move forward past the billboard and reach the fire hydrant -> "left", "billboard", "front", "fire hydrant"
            Turn left, move forward past the tree and reach the fire hydrant -> "left", "tree", "front", "fire hydrant"
            Go forward, past the fire hydrant and stop in front of the billboard -> "front", "fire hydrant", "front", "billboard"
            Go forward, past the traffic cone and stop in front of the tree -> "front", "traffic cone", "front", "tree"
            Go forward, past the tree and stop in front of the billboard -> "front", "tree", "front", "billboard"
            Go forward, past the billboard and stop in front of the tree -> "front", "billboard", "front", "tree"
            Go forward, past the tree and stop in front of the traffic cone -> "front", "tree", "front", "traffic cone"
            Walk straight to the billboard, turn right, and proceed until you reach a traffic cone -> "front", "billboard", "right", "traffic cone"
            Go straight ahead to the traffic cone, then turn left and continue to the billboard -> "front", "traffic cone", "left", "billboard"
            Turn left, walk straight to the billboard, then turn left again to reach the trash -> "left", "billboard", "left", "trash"
            Turn right, walk straight to the barrel, turn left and walk to the fire hydrant -> "right", "barrel", "left", "fire hydrant"
            Move forward to the traffic cone, turn right and continue to the billboard -> "front", "traffic cone", "right", "billboard"
            Go forward to the tractor trailer -> "front", "tractor trailer"
            Go forward to the tree -> "front", "tree"
            Walk forward to the tree, then turn right, bypass pedestrians and continue to the bench -> "front", "tree", "right", "bench"
            Turn around, go straight to the billboard -> "back", "billboard"
            Move forward past the bench, turn left and stop at the tree -> "front", "bench", "left", "tree"
            Turn right, go straight past the traffic cone, then turn back to the barrel -> "right", "traffic cone", "back", "barrel"
            Walk straight to the fire hydrant, turn left and proceed to the tractor trailer -> "front", "fire hydrant", "left", "tractor trailer"
            Go forward to the bench, turn right and stop at the traffic cone -> "front", "bench", "right", "traffic cone"
            Turn left, move forward past the billboard and reach the fire hydrant -> "left", "billboard", "front", "fire hydrant"
            Turn left, move forward past the tree and reach the fire hydrant -> "left", "tree", "front", "fire hydrant"
            Turn left, move forward past the fire hydrant and reach the tree -> "left", "fire hydrant", "front", "tree"
            Move forward to the traffic cone, turn left and continue to the trash -> "front", "traffic cone", "left", "trash"
            Turn around, go straight to the barrel, turn right and walk to the tractor trailer -> "back", "barrel", "right", "tractor trailer"
            Go straight past the billboard, turn left and stop at the tree -> "front", "billboard", "left", "tree"
            Turn right, move forward to the fire hydrant, then turn back to the bench -> "right", "fire hydrant", "back", "bench"
            Walk straight to the trash, turn right and proceed to the billboard -> "front", "trash", "right", "billboard"
            Move forward past the tractor trailer, turn left and stop at the barrel -> "front", "tractor trailer", "left", "barrel"
            move forward and stop at the tree -> "front", "tree"
            move forward to the tree, turn right, go straight and stop at the traffic cone -> "front", "tree", "right", "traffic cone"
            turn back, go straight to the tree, turn right, move until reach the bench -> "back", "tree", "right", "bench"
            head to your right hand side and go to the bench -> "right", "bench"
            turn back, move forward to the tree, turn right, walk until you see a traffic cone -> "back", "tree", "right". "traffic cone"
            move forward to the tractor trailer -> "front", "tractor trailer"
            go forward, past the fire hydrant and stop in front of the billboard -> "front", "fire hydrant", "front", "billboard"
            Walk straight to the billboard, turn right, and proceed until you reach a traffic cone -> "front", "billboard", "right", "traffic cone"
            Go straight ahead to the traffic cone, then turn left and continue to the billboard ->"front", "traffic cone", "left", "billboard"
            Turn left, walk straight to the billboard, then turn left again to reach the trash -> "left", "billboard", "left", "trash"
            turn right, walk straight to the barrel, turn left and walk to the fire hydrant -> "right", "barrel", "left", "fire hydrant" 
            move forward to the traffic cone, turn right and continue to the billboard -> "front", "traffic cone", "right", "billboard"
            move forward to the tractor trailer -> "front", "tractor trailer"
            go forward to the tree -> "front", "tree"
            walk forward to the tree, then turn right, bypass pedestrians and continue to the bench -> "front", "tree", "right", "bench"

            请解析以下指令：
            {language_instr}

            严格按照规则输出：
            - 只输出方向和目标物体
            - 用双引号、逗号分隔
            - 不要输出其它文字
        """


        response = openai.chat.completions.create(
            model="qwen2.5vl:7b",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=3000
        )


        text = response.choices[0].message.content.strip()
        return text
        
    except Exception as e:
        raise Exception(f"解析方向失败: {str(e)}")

def validate_direction(direction):
    """
    验证返回的方向是否有效
    
    Args:
        direction (str): 要验证的方向字符串
    
    Returns:
        bool: 如果方向有效返回True，否则返回False
    """
    valid_directions = [
        "front", "back", "left", "right",
    ]

    valid_objects = {
        "trash", "bench", "billboard", "tree", "tractor trailer", "barrel", "fire hydrant", "traffic cone"
    }

    # 按 ", " 分割字符串，再去除每个元素的引号
    direction = [item.strip('"') for item in direction.split(', ')]

    flag = True

    for index, item in enumerate(direction):
        if index % 2 == 0:  # 索引为偶数
            flag = flag and item.lower() in valid_directions
        if index % 2 == 1:
            flag = flag and item.lower() in valid_objects

    return flag

def analyze_sample_coverage():
    """
    分析few-shot样本的覆盖情况
    
    Returns:
        dict: 包含各方向的样本数量和覆盖情况
    """
    # 从函数中提取样本（这里手动统计）
    samples = {
        "front":32,      # "Go straight ahead to the building", "Head towards the mountain"
        "back":12,       # "Turn around and walk to the entrance", "Go back to where you came from"
        "left":31,       # "Turn left and go to the store", "Take a left turn and head towards the lake"
        "right":30,      # "Turn right and proceed to the parking lot", "Make a right turn and go to the bridge"
        "trash":13,
        "bench":14,
        "billboard":14,
        "tree":14,
        "tractor trailer":2,
        "barrel":11,
        "fire hydrant":12,
        "traffic cone":13
    }
    
    total_samples = sum(samples.values())
    coverage = {direction: count for direction, count in samples.items()}
    coverage["total"]= total_samples
    
    return coverage

if __name__ == "__main__":
    # 显示样本覆盖情况
    print("=== Few-shot样本覆盖情况 ===")
    coverage = analyze_sample_coverage()
    for direction, count in coverage.items():
        if direction != "total":
            print(f"{direction}: {count}个样本")
    print(f"总计: {coverage['total']}个样本")
    print("=" * 50)
    
    # 测试代码
    test_instructions = [
    
    ]
    
    print("\n=== 测试结果 ===")
    for i, instruction in enumerate(test_instructions, 1):
        try:
            result = parse_goal_direction(instruction)
            print(f"测试 {i}: {instruction}")
            print(f"结果: {result}")
            print(f"有效: {validate_direction(result)}")
            print("-" * 50)
        except Exception as e:
            print(f"测试 {i}: 处理指令 '{instruction}' 时出错: {e}")
            print(f"结果: {result}")
            print("-" * 50)
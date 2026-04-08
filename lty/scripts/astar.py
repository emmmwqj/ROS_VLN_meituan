import heapq
import math

class AStarPlanner:
    def __init__(self, grid_map, turn_cost=0.5):
        """
        grid_map: 2D列表或numpy数组，0表示可通行，1表示障碍
        turn_cost: 转向惩罚权重
        """
        self.grid_map = grid_map
        self.height = len(grid_map)
        self.width = len(grid_map[0])
        self.turn_cost = turn_cost

    def heuristic(self, a, b):
        """欧氏距离启发函数"""
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def get_neighbors(self, node):
        """返回当前节点的可通行邻居（包括斜向）"""
        neighbors = []
        x, y = node
        directions = [(-1,0),(1,0),(0,-1),(0,1), (-1,-1), (-1,1), (1,-1), (1,1)]
        for dx, dy in directions:
            nx, ny = x + dx, y + dy
            if 0 <= nx < self.width and 0 <= ny < self.height:
                if self.grid_map[ny][nx] == 0:
                    neighbors.append((nx, ny))
        return neighbors

    def direction(self, from_node, to_node):
        """计算从from_node指向to_node的单位方向向量"""
        dx = to_node[0] - from_node[0]
        dy = to_node[1] - from_node[1]
        length = math.hypot(dx, dy)
        if length == 0:
            return (0, 0)
        return (dx / length, dy / length)

    def is_turn(self, prev_dir, new_dir, threshold=0.1):
        """
        判断是否转弯，点积<1-threshold视为转弯
        threshold越小，越严格判断为转弯
        """
        dot = prev_dir[0]*new_dir[0] + prev_dir[1]*new_dir[1]
        return dot < (1 - threshold)

    def plan(self, start, goal):
        """
        start, goal: (x,y)格点坐标
        返回路径列表[(x1,y1), (x2,y2), ...]
        """
        open_set = []
        # 起点方向设为None，起点不算转向惩罚
        start_dir = None  
        heapq.heappush(open_set, (0, start, start_dir))

        came_from = {}
        # g_score和f_score的key是(node, direction)，direction为方向向量或None
        g_score = {(start, start_dir): 0}
        f_score = {(start, start_dir): self.heuristic(start, goal)}

        while open_set:
            _, current, current_dir = heapq.heappop(open_set)

            if current == goal:
                return self.reconstruct_path(came_from, (current, current_dir))

            for neighbor in self.get_neighbors(current):
                move_dir = self.direction(current, neighbor)
                dist = math.hypot(neighbor[0] - current[0], neighbor[1] - current[1])
                cost = dist

                # 只有当前方向不为None且转向时才加转弯代价
                if current_dir is not None and self.is_turn(current_dir, move_dir):
                    cost += self.turn_cost

                tentative_g = g_score.get((current, current_dir), float('inf')) + cost

                if tentative_g < g_score.get((neighbor, move_dir), float('inf')):
                    came_from[(neighbor, move_dir)] = (current, current_dir)
                    g_score[(neighbor, move_dir)] = tentative_g
                    f_score[(neighbor, move_dir)] = tentative_g + self.heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score[(neighbor, move_dir)], neighbor, move_dir))

        # 找不到路径返回None
        return None

    def reconstruct_path(self, came_from, current_state):
        """
        逆向回溯路径，返回节点列表，不含方向信息
        current_state: (node, direction)
        """
        path = []
        state = current_state
        while state in came_from:
            node, _ = state
            path.append(node)
            state = came_from[state]
        # 加上起点
        node, _ = state
        path.append(node)
        path.reverse()
        return path


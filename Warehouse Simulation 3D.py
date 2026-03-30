# --- Импорты ---
from __future__ import annotations

import heapq
import logging
import math
import sys
import random
from dataclasses import dataclass
from functools import partial
from typing import Dict, List, Optional, Set, Tuple

from vpython import (
    box, button, canvas, color, compound, curve, label, menu,
    rate, scene, slider, vector, winput, wtext
)

# --- Константы (ВСЕ магические числа тут) ---

# Размеры сцены и объектов
GRID_SIZE = 50
CELL_SIZE = 1.0
GRID_Y_OFFSET = 0.01
GRID_LINE_THICKNESS = 0.02
FLOOR_PLANE_OPACITY_BASE = 0.5
FLOOR_PLANE_OPACITY_DELTA = 0.1

# Стеллажи
SHELF_LENGTH = 4
SHELF_WIDTH = 1
SHELF_LEVELS = 5
SHELF_SLOTS = 4
SHELF_OPACITY = 0.65
MIN_AISLE_WIDTH = 2
SHELF_LEVEL_COLORS = [vector(0, i / (SHELF_LEVELS - 1), 1) for i in range(SHELF_LEVELS)]
SHELF_STORE_OFFSET = 1.15
SHELF_STORE_ZONE_COLOR = vector(0.9, 0.9, 0.3)
CROSS_AISLE_INTERVAL = 5
PERPENDICULAR_AISLE_INTERVAL = 5

# Парковка и зоны
ROBOTS_COUNT_MAX = 20
PARKING_ROW_SPACING = 4
PARKING_CELL_OFFSET = 3
PARKING_LABEL_HEIGHT = 0.35
PARKING_BOX_HEIGHT = 0.02

LOAD_ZONE_SIZE = (10, 2)
LOAD_ZONE_BOX_HEIGHT = 0.02
LOAD_ZONE_LABEL_HEIGHT = 10
UNLOAD_ZONE_LABEL_HEIGHT = 10

LOAD_ZONE_COLOR = color.green
LOAD_ZONE_COLOR_ALERT = color.red
UNLOAD_ZONE_COLOR = color.red

# Роботы
ROBOT_SIZE = vector(0.9 * CELL_SIZE, 0.5 * CELL_SIZE, 0.9 * CELL_SIZE)
ROBOT_COLOR = color.blue
ROBOT_Y_OFFSET = ROBOT_SIZE.y / 2
SLOW_STATE_COLOR = color.orange
MAX_ROBOT_CAPACITY = 5       # верхний предел значения грузоподъемности в GUI

# --- NN+2-opt ---
MAX_POINTS_NN2OPT = 10      # ≤ 5 грузов  (Pick + Drop)
OPT_ITER_LIMIT    = 100    # максимум итераций алгоритма 2-opt

# Грузы
CARGO_SIZE = vector(0.3, 0.3, 0.3)
CARGO_COLOR = vector(0.4, 0.26, 0.13)
CARGO_ON_ROBOT_OFFSET = vector(0, 0.4, 0)
CARGO_RESERVED_COLOR  = color.black
CARGO_STORED_COLOR    = color.yellow
CARGO_REQUESTED_COLOR = color.red

NEAR_CARGO_DIST      = 6      # ≤ D клеток считаем «рядом» для следующего load
LOOKUP_IDLE_TICKS    = 8      # сколько тиков ищём груз перед выгрузкой

# UI
SCENE_WIDTH = 1400
SCENE_HEIGHT = 920
TABLE_WIDTH = 320
TICK_MIN, TICK_MAX = 0.1, 1.0
GEN_MIN, GEN_MAX = 1, 20
COUNT_MIN, COUNT_MAX = 1, ROBOTS_COUNT_MAX

# Метки сторон света
DIRECTIONS_LABELS = [
    ("СЕВЕР", GRID_SIZE * CELL_SIZE / 2, -7 * CELL_SIZE, 'center'),
    ("ЮГ", GRID_SIZE * CELL_SIZE / 2, (GRID_SIZE + 6) * CELL_SIZE, 'center'),
    ("ЗАПАД", -7 * CELL_SIZE, GRID_SIZE * CELL_SIZE / 2, 'center'),
    ("ВОСТОК", (GRID_SIZE + 6) * CELL_SIZE, GRID_SIZE * CELL_SIZE / 2, 'center')
]
DIRECTION_LABEL_HEIGHT = 16

# Алгоритмика и задержки
SLOW_TICKS = 3
LOAD_TIME_TICKS = 2
UNLOAD_TIME_BASE = 2
UNLOAD_ZONE_TIME_TICKS = 2
HEAD_TO_HEAD_DELAY = 1
SMART_WAIT_TICKS = 3
CHARGE_TIME_TICKS = 60

# --- Карта dx/dz на русские направления ---
DIR_TO_NAME = {
    (0, -1): "Север",
    (0, 1): "Юг",
    (1, 0): "Восток",
    (-1, 0): "Запад"
}

# --- Логирование ---
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s: %(message)s")
logging.getLogger().setLevel(logging.DEBUG)

# --- Типы ---
Cell = Tuple[int, int]

# --- Инкапсуляция глобального состояния симуляции ---
class World:
    """Хранилище всех «глобальных» коллекций и счётчиков."""
    def __init__(self):
        # списки и словари объектов
        self.ROBOTS: List[Robot] = []
        self.CARGOS: Dict[int, Cargo] = {}
        self.SHELVES: List[Shelf] = []
        self.SHELF_STORE_CELLS: Dict[Tuple[int, int], Tuple[Shelf, int]] = {}

        # зоны и препятствия
        self.UNLOAD_REQUESTS: Set[int] = set()
        self.UNLOAD_ZONE_OCCUPIED: Set[Cell] = set()
        self.PARKING_ZONES: List[Cell] = []
        self.PARKING_OBJS: List = []
        self.DIRECTION_LABEL_OBJS: List = []

        # статические и динамические препятствия
        self.STATIC_OBSTACLES: Set[Cell] = set()
        self.DYNAMIC_OBSTACLES: Dict[Cell, box] = {}

        # вспомогательные структуры
        self.PROPOSED_CELLS: Dict[Cell, List[Robot]] = {}
        self.OCCUPIED_NOW: Set[Cell] = set()

        # сцена и визуальные объекты
        self.FLOOR_PLANE = None
        self.MAIN_SCENE = None

        # генератор ID и флаги
        self.CARGO_ID_SEQ: int = 1
        self.CARGO_GEN_STOPPED: bool = False
        self.CARGO_GEN_ENABLED: bool = True
        self.UNLOAD_REQ_ENABLED: bool = True

        # счётчики
        self.TICK_COUNTER: int = 0

# глобальный экземпляр — вместо десятков module-level-переменных
world = World()

# --- Статистика симуляции ---
class SimStats:
    ticks:                int = 0      # сколько тиков прошло
    cargo_generated:      int = 0      # всего создано грузов
    shelf_current:        int = 0      # лежит на полках прямо сейчас
    shelf_total:          int = 0      # всего выгружено на полки
    zone_total:           int = 0      # всего доставлено в выгруз-зону
    max_route_len:        int = 0      # самый длинный построенный маршрут
    total_route_len:      int = 0      # суммарная длина всех маршрутов
    route_cnt:            int = 0      # сколько маршрутов построено
    cells_moved:          int = 0      # сколько клеток прошли все роботы

    @classmethod
    def avg_route_len(cls) -> float:
        return cls.total_route_len / cls.route_cnt if cls.route_cnt else 0.0


# --- Вспомогательные функции координат ---
def world_to_cell(pos: vector) -> Cell:
    """Переводит позицию вектора в ячейку сетки."""
    return int(pos.x // CELL_SIZE), int(pos.z // CELL_SIZE)

def cell_to_world(cell: Cell, y_offset: float = ROBOT_Y_OFFSET) -> vector:
    """Переводит координаты ячейки в мировые координаты."""
    x, z = cell
    return vector((x + 0.5) * CELL_SIZE, y_offset, (z + 0.5) * CELL_SIZE)

def is_cell_in_load_zone(cell: Cell) -> bool:
    """Проверяет, находится ли ячейка в зоне погрузки."""
    return cell in load_zone_cells()

# --- Обёртки генерации 3D объектов ---
def _make_box(pos: vector, size: vector, color_v: vector, opacity: float = 1.0, canvas_=None) -> box:
    """Создаёт коробку с параметрами."""
    return box(canvas=canvas_ or world.MAIN_SCENE, pos=pos, size=size, color=color_v, opacity=opacity)

def _make_label(pos: vector, text: str, color_v=color.white, height=10, box_val=False, opacity=0.85, align='center', canvas_=None) -> label:
    """Создаёт подпись (label) с параметрами."""
    return label(canvas=canvas_ or world.MAIN_SCENE, pos=pos, text=text, color=color_v,
                 height=height, box=box_val, opacity=opacity, align=align)
                 
                 
# --- Task и TaskManager ---
class Task:
    """Класс задачи для робота (load/unload/parking/...)"""
    def __init__(
        self, task_type: str, goal_cell: Cell,
        cargo_id: Optional[int] = None,
        shelf: Optional['Shelf'] = None,
        shelf_level: Optional[int] = None,
        shelf_slot: Optional[int] = None
    ):
        self.task_type = task_type
        self.goal_cell = goal_cell
        self.cargo_id = cargo_id
        self.shelf = shelf
        self.shelf_level = shelf_level
        self.shelf_slot = shelf_slot
        self.active = True

    def __repr__(self):
        return (f"Task(type={self.task_type}, goal={self.goal_cell}, "
                f"cargo={self.cargo_id}, shelf={getattr(self.shelf, 'base_x', None)},"
                f" level={self.shelf_level}, slot={self.shelf_slot}, active={self.active})")
                
class TaskManager:
    """Диспетчер задач (расширяется далее)."""
    def __init__(self):
        self.tasks: List[Task] = []

    def add_task(self, task: Task):
        """Добавляет задачу в общий пул."""
        self.tasks.append(task)

    def remove_task(self, task: Task):
        """Удаляет задачу из пула."""
        if task in self.tasks:
            self.tasks.remove(task)

    def get_all(self) -> List[Task]:
        """Возвращает все задачи."""
        return self.tasks

    def clear(self):
        """Очищает все задачи."""
        self.tasks.clear()

    def validate_all_tasks(self):
        """Централизованно проверяет валидность всех задач у роботов и сбрасывает невалидные."""
        for robot in world.ROBOTS:
            if not robot.task:
                continue
            if not self._is_task_valid(robot, robot.task):
                robot.clear_task()
                robot.state = "Ожидание"
                robot.body.color = ROBOT_COLOR

    def _is_task_valid(self, robot: "Robot", task: Task) -> bool:
        """Проверка, остаётся ли задача выполнимой и актуальной."""
        if not task.active:
            return False

        cargo = world.CARGOS.get(task.cargo_id) if task.cargo_id else None

        if task.task_type == "load":
            return cargo and cargo.state in ("free", "reserved") and cargo.cell == task.goal_cell

        if task.task_type == "unload":
            shelf, lv, sl = task.shelf, task.shelf_level, task.shelf_slot
            return (
                cargo
                and cargo.state == "on_robot"
                and task.cargo_id in robot.carried
                and shelf
                and shelf.occupied[lv][sl] is None
            )

        if task.task_type == "pickup_shelf":
            return (cargo and cargo.state in ("stored", "reserved") and task.shelf
                    and task.shelf.occupied[task.shelf_level][task.shelf_slot] == cargo.id)

        if task.task_type == "unload_zone":
            busy_cells = world.UNLOAD_ZONE_OCCUPIED - {robot.unload_zone_cell}
            return cargo and cargo.state == "on_robot" and task.goal_cell not in busy_cells

        if task.task_type == "recharge":
            # задача зарядки актуальна, пока робот ещё не перешёл в состояние «Зарядка»
            # и целевая парковочная клетка существует
            return task.goal_cell in world.PARKING_ZONES

        return True

# Глобальный менеджер задач (может быть расширен, но хранит только назначенные задачи)
TASK_MANAGER = TaskManager()

# --- A* ---
def is_cell_blocked_for(robot: "Robot", target: Cell) -> bool:
    """Проверяет, заблокирована ли ячейка для робота (занята препятствием или другим роботом)."""
    if target in world.STATIC_OBSTACLES or target in robot.known_dynamic_obstacles:
        return True
    for other in world.ROBOTS:
        if other is robot:
            continue
        if other.cell == target:
            return True
    return False

def a_star(start: Cell, goal: Cell,
           obstacles: Set[Cell], robot: "Robot" = None) -> Optional[List[Cell]]:
    """Поиск кратчайшего пути A*.  
       Если goal == None → маршрут невозможен (возвращаем None)."""
    if goal is None:                     # <-- защита от None
        return None

    h = lambda c: abs(c[0] - goal[0]) + abs(c[1] - goal[1])
    open_q = [(h(start), 0, start, None)]
    came_from: Dict[Cell, Optional[Cell]] = {}
    g_cost = {start: 0}
    visited = set()
    while open_q:
        _, g, current, parent = heapq.heappop(open_q)
        if current in visited:
            continue
        visited.add(current)
        came_from[current] = parent
        if current == goal:
            path = []
            while current and current != start:
                path.append(current)
                current = came_from[current]
            return list(reversed(path))
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = (current[0] + dx, current[1] + dz)
            if nb in obstacles or not (0 <= nb[0] < GRID_SIZE and 0 <= nb[1] < GRID_SIZE):
                continue
            if robot is not None and is_cell_blocked_for(robot, nb):
                continue
            ng = g + 1
            if ng < g_cost.get(nb, 1e9):
                g_cost[nb] = ng
                heapq.heappush(open_q, (ng + h(nb), ng, nb, current))
    return None

# --- Оптимизационный планировщик маршрутов ---
class RoutePlanner:
    """
    Планировщик маршрутов.

    Поддерживает два режима:
        • Primitive   – одиночная цель, прокси к A* (поведение прежнее);
        • NN+2-opt    – упорядочивает ≤ MAX_POINTS_NN2OPT точек (Pick/Drop) по TSP-метрике
                        «манхэттен»:
              1. Nearest-Neighbour строит жадный путь;
              2. Two-opt улучшает его локальными перестановками рёбер.

    Ограничения:
        – OPT_ITER_LIMIT не даёт two-opt зациклиться;
        – Первая точка списка – текущая позиция, она остаётся фиксированной.

    Грузоподъёмность робота = 1 не мешает пакетированию: задачи
    исполняются последовательно, робот в каждый момент работает
    лишь с одним грузом.
    """

    # --- прокси к существующему A* ---
    @staticmethod
    def path_a_star(start: Cell, goal: Cell, robot: "Robot" | None) -> List[Cell] | None:
        return a_star(start, goal, world.STATIC_OBSTACLES, robot)

    @staticmethod
    def plan_single(robot: "Robot", goal_cell: Cell) -> List[Cell]:
        """
        Primitive-режим: обёртка над A*.
        """
        return RoutePlanner.path_a_star(robot.cell, goal_cell, robot)

    # --- helpers ---
    @staticmethod
    def _manhattan(a: Cell, b: Cell) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    # кэш для всех пар клеток
    _distance_cache: Dict[Tuple[Cell, Cell], int] = {}

    @staticmethod
    def _astar_dist(a: Cell, b: Cell) -> int:
        """
        Возвращает закэшированную A*-длину пути между a и b
        по статическим препятствиям. inf, если пути нет.
        """
        key = (a, b)
        if key not in RoutePlanner._distance_cache:
            path = a_star(a, b, world.STATIC_OBSTACLES)
            RoutePlanner._distance_cache[key] = len(path) if path is not None else float('inf')
        return RoutePlanner._distance_cache[key]

    @staticmethod
    def _nearest_neighbour(points: List[Cell]) -> List[Cell]:
        """Жадный порядок точек по A*-длине, фиксируя points[0] стартовой."""
        if len(points) <= 2:
            return points[:]
        unvis = points[1:]
        order = [points[0]]
        curr = points[0]
        while unvis:
            # A* через кэш
            nxt = min(unvis, key=lambda p: RoutePlanner._astar_dist(curr, p))
            order.append(nxt)
            unvis.remove(nxt)
            curr = nxt
        return order

    @staticmethod
    def _path_len(path: List[Cell]) -> int:
        """Суммарная A*-длина маршрута."""
        return sum(
            RoutePlanner._astar_dist(path[i], path[i + 1])
            for i in range(len(path) - 1)
        )

    @staticmethod
    def _two_opt(order: List[Cell]) -> List[Cell]:
        """
        Улучшаем порядок обменом рёбер. Первую точку не меняем.
        Останавливаемся после 10 неудачных проходов или OPT_ITER_LIMIT.
        """
        if len(order) <= 3:
            return order
        best = order[:]
        best_len = RoutePlanner._path_len(best)
        iter_no_improve = 0
        iters = 0
        while iters < OPT_ITER_LIMIT and iter_no_improve < 10:
            improved = False
            n = len(best)
            # индексы 1..n-2 — не трогаем 0 (старт)
            for i in range(1, n - 2):
                for j in range(i + 1, n - 1):
                    new = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                    new_len = RoutePlanner._path_len(new)
                    if new_len < best_len:
                        best, best_len = new, new_len
                        improved = True
                        break
                if improved:
                    break
            iter_no_improve = 0 if improved else iter_no_improve + 1
            iters += 1
        return best

    # --- публичный интерфейс ---
    @staticmethod
    def plan_waypoints(points: List[Cell]) -> List[Cell]:
        """
        Получает список точек [start, p1, p2 …], возвращает их
        оптимизированный порядок (start остаётся первым).
        """
        if len(points) <= 2:
            return points[:]
        # очищаем кэш расстояний для нового набора точек
        RoutePlanner._distance_cache.clear()
        greedy = RoutePlanner._nearest_neighbour(points)
        optimized = RoutePlanner._two_opt(greedy)
        return optimized

# --- УТИЛИТА ДОСТИЖИМОСТИ ---
def is_cell_reachable(robot: "Robot", goal: Cell) -> bool:
    """Быстрая проверка, может ли robot построить маршрут к goal.

    Используем тот же набор препятствий, что и assign_path,
    но НЕ меняем внутреннее состояние робота.
    """
    obstacles = world.STATIC_OBSTACLES | {r.cell for r in world.ROBOTS if r is not robot}
    obstacles |= robot.known_dynamic_obstacles
    return a_star(robot.cell, goal, obstacles, robot) is not None


# --- Класс Shelf ---
class Shelf:
    """Класс для хранения информации о полке и её слотах."""
    def __init__(self, x: int, z: int):
        self.base_x = x
        self.base_z = z
        self.occupied = [[None for _ in range(SHELF_SLOTS)] for _ in range(SHELF_LEVELS)]
        self.reserved = [[None for _ in range(SHELF_SLOTS)] for _ in range(SHELF_LEVELS)]

    def find_free_spot(self) -> Optional[Tuple[int, int]]:
        """Находит свободный слот."""
        for level in range(SHELF_LEVELS):
            for slot in range(SHELF_SLOTS):
                if self.occupied[level][slot] is None and self.reserved[level][slot] is None:
                    return (level, slot)
        return None

    def reserve_spot(self, cargo_id: int, robot_id: int) -> Optional[Tuple[int, int]]:
        """Резервирует слот за грузом/роботом."""
        spot = self.find_free_spot()
        if spot is not None:
            level, slot = spot
            self.reserved[level][slot] = (cargo_id, robot_id)
            return (level, slot)
        return None

    def free_reservation(self, cargo_id: int):
        """Освобождает резервирование слота."""
        for level in range(SHELF_LEVELS):
            for slot in range(SHELF_SLOTS):
                if self.reserved[level][slot] and self.reserved[level][slot][0] == cargo_id:
                    self.reserved[level][slot] = None

    def store_cargo(self, cargo_id: int, level: int, slot: int):
        """Кладёт груз на слот полки, фиксирует ссылки и корректно ставит 3-D-box."""
        self.occupied[level][slot] = cargo_id
        self.reserved[level][slot] = None

        cargo = world.CARGOS.get(cargo_id)
        if cargo:
            cargo.shelf_ref   = self
            cargo.shelf_level = level
            cargo.shelf_slot  = slot
            cargo.state       = "stored"
            cargo.cell        = None

            # позиция внутри стеллажа
            wx = (self.base_x + slot + 0.5) * CELL_SIZE
            wz = (self.base_z + SHELF_WIDTH / 2) * CELL_SIZE
            wy = GRID_Y_OFFSET + (level + 0.5) * CELL_SIZE
            cargo.obj.pos   = vector(wx, wy, wz)
            cargo.obj.color = CARGO_STORED_COLOR

        SimStats.shelf_current += 1
        SimStats.shelf_total   += 1

    def remove_cargo(self, cargo_id: int):
        """Удаляет груз с полки и из резервов."""
        for level in range(SHELF_LEVELS):
            for slot in range(SHELF_SLOTS):
                if self.occupied[level][slot] == cargo_id:
                    self.occupied[level][slot] = None
                if self.reserved[level][slot] and self.reserved[level][slot][0] == cargo_id:
                    self.reserved[level][slot] = None

    def is_full(self) -> bool:
        """Проверяет, заполнена ли вся полка."""
        for level in range(SHELF_LEVELS):
            for slot in range(SHELF_SLOTS):
                if self.occupied[level][slot] is None:
                    return False
        return True

# --- Класс Cargo ---
class Cargo:
    """Груз – визуальный box и набор флагов."""

    def __init__(self, cid: int, cell: Cell):
        self.id = cid
        self.state = "free"            # free / reserved / on_robot / stored
        self.for_unload_zone = False

        # --- расположение относительно склада / полки ---
        self.cell: Optional[Cell] = cell
        self.shelf_ref: Optional["Shelf"] = None
        self.shelf_level: Optional[int] = None
        self.shelf_slot: Optional[int] = None

        # --- 3-D-объект ---
        self.obj = _make_box(
            cell_to_world(cell, y_offset=CARGO_SIZE.y / 2),
            CARGO_SIZE, CARGO_COLOR
        )

    # --- переходы состояний ---
    def set_on_robot(self, rob: "Robot"):
        """
        Кладёт груз на робота.

        Расположение = базовый офсет + «номер в стопке».
        """
        self.state = "on_robot"
        idx = len(rob.carried)                 # до append()
        self.obj.pos = (rob.body.pos + CARGO_ON_ROBOT_OFFSET +
                        vector(0, idx * CARGO_SIZE.y * 1.2, 0))
        self.obj.color = (CARGO_REQUESTED_COLOR
                          if self.for_unload_zone
                          else CARGO_COLOR)

    def update_on_robot(self, rob: "Robot", idx: int):
        """Обновляет позицию груза, когда робот едет."""
        self.obj.pos = (rob.body.pos + CARGO_ON_ROBOT_OFFSET +
                        vector(0, idx * CARGO_SIZE.y * 1.2, 0))

    # --- утилиты ---
    def set_reserved(self):
        """Помечает груз зарезервированным (чёрный / красный)."""
        self.state = "reserved"
        self.obj.color = (CARGO_REQUESTED_COLOR
                          if self.for_unload_zone
                          else CARGO_RESERVED_COLOR)

    def set_free(self):
        """Сбрасывает флаг reserve."""
        self.state = "free"
        self.obj.color = CARGO_COLOR
        self.for_unload_zone = False

    def remove(self):
        """Удаляет визуальный объект со сцены."""
        self.obj.visible = False

# --- Класс Robot ---
class Robot:
    """Робот, перемещающийся по сетке склада и взаимодействующий с грузами."""
    def __init__(self, robot_id: int, cell: Cell):
        # --- базовые поля ---
        self.robot_id = robot_id
        self.cell = cell
        self.state = "Ожидание"

        # --- грузоподъёмность ---
        self.capacity: int = cfg.capacity
        self.carried: List[int] = []

        # --- визуальное тело робота ---
        self.body = _make_box(
            cell_to_world(cell),
            ROBOT_SIZE, ROBOT_COLOR
        )
        self.label = _make_label(
            self.body.pos + vector(0, ROBOT_SIZE.y / 2 + 0.01, 0),
            str(robot_id)
        )

        # --- навигация / маршруты ---
        self.path: List[Cell] = []
        self.path_goal: Optional[Cell] = None
        self.next_cell_at = 0
        self.route_color = vector(random.uniform(0.3, 1), random.uniform(0.3, 1), random.uniform(0.3, 1))
        self.route_curve = curve(canvas=world.MAIN_SCENE, radius=GRID_LINE_THICKNESS,
                                 color=self.route_color)

        # --- временные флаги/счётчики ---
        self.wait_ticks = 0
        self.slow_until = 0
        self.known_dynamic_obstacles: Set[Cell] = set()
        self.busy_to_tick = 0

        # --- task-менеджмент ---
        self.task: Optional[Task] = None
        self.future_waypoints: List[Task] = []       # очередь NN-пакета

        # --- вспомогательные поля ---
        self.unload_target: Optional[Tuple[Cell, Shelf, int, int]] = None
        self.unload_ticks_left: int = 0
        self.unload_zone_cell: Optional[Cell] = None
        self.unload_zone_ticks_left = 0
        self.pickup_target: Optional[Tuple[Cell, Shelf, int, int]] = None
        self.pickup_ticks_left = 0
        self.want_recharge: bool = False
        self.charging_ticks_left: int = 0
        self.stuck_ticks = 0
        self.cargo_id: Optional[int] = None
        
    # --- адаптеры для обратной совместимости ---
    @property
    def cargo(self) -> int:
        """Сколько ящиков прямо сейчас на роботе."""
        return len(self.carried)

    @cargo.setter
    def cargo(self, value: int):
        """
        Сеттер оставлен только для обратной совместимости
        """
        if value == 0:
            self.carried.clear()
        # другие значения игнорируем — новый поток кода управляет carried

    # --- last_cargo_id ---
    @property
    def last_cargo_id(self) -> Optional[int]:
        """ID верхнего ящика (только чтение для старого кода)."""
        return self.carried[-1] if self.carried else None

    def assign_task(self, task: Task):
        """Назначает новую задачу роботу (с учётом грузоподъёмности)."""
        # --- защита от лишней погрузки ---
        if self.cargo >= self.capacity and task.task_type in ("load", "pickup_shelf"):
            logging.warning(f"Тик: {SimStats.ticks}. [R{self.robot_id}] попытка назначить '{task.task_type}' при переполненном роботе")
            return

        # --- защита: не назначаем выгрузку, если робот не несёт этот груз ---
        if task.task_type == "unload" and task.cargo_id not in self.carried:
            logging.warning(
                f"Тик: {SimStats.ticks}. [R{self.robot_id}] "
                f"попытка назначить 'unload' для груза {task.cargo_id}, "
                "которого нет на роботе — пропускаю"
            )
            return

        # --- сбрасываем предыдущую задачу ---
        if self.task is not None:
            self.clear_task()

        # --- регистрируем новую ---
        self.task = task
        TASK_MANAGER.add_task(task)

        # --- инициализация по типу задачи ---
        if task.task_type == "unload_zone":
            self.unload_zone_cell = task.goal_cell

        elif task.task_type == "unload":
            # цель полки нужна confirm_move, чтобы вовремя перейти в «Выгрузка»
            self.unload_target = (
                task.goal_cell,
                task.shelf,
                task.shelf_level,
                task.shelf_slot
            )
            self.unload_ticks_left = 0

        elif task.task_type == "pickup_shelf":
            # аналогично запоминаем цель забора со стеллажа
            self.pickup_target = (
                task.goal_cell,
                task.shelf,
                task.shelf_level,
                task.shelf_slot
            )
            self.pickup_ticks_left = 0

        # ---- строим маршрут ---
        self.assign_path(task.goal_cell, force=True)

    def clear_task(self):
        """
        Полностью сбрасывает текущую задачу и связанные
        с ней ресурсы, а также сбрасывает внутреннее состояние робота.
        """
        # 1) освободить ресурсы текущей задачи
        self._release_task_resources()

        # 2) очистить NN-очередь (если есть)
        if self.future_waypoints and cfg.algorithm == "NN+2-opt":
            for t in self.future_waypoints:
                if t.task_type == "unload" and t.shelf:
                    t.shelf.free_reservation(t.cargo_id)
                elif t.task_type == "unload_zone":
                    world.UNLOAD_ZONE_OCCUPIED.discard(t.goal_cell)
            self.future_waypoints.clear()

        # 3) сбросить все внутренние поля робота
        self.task                = None
        self.path                = []
        self._clear_route()
        self.path_goal           = None
        self.stuck_ticks         = 0
        self.wait_ticks          = 0
        self.cargo_id            = None
        self.unload_target       = None
        self.unload_ticks_left   = 0
        self.unload_zone_cell    = None
        self.unload_zone_ticks_left = 0

        # 4) сброс состояния PICKUP
        self.pickup_target       = None
        self.pickup_ticks_left   = 0

    def _release_task_resources(self):
        """
        Снимает только ресурсы текущей задачи:
        • убирает из TASK_MANAGER,
        • освобождает слот полки / зону / резерв груза,
        • помечает задачу inactive.
        Без изменения других внутренних полей робота.
        """
        if not self.task:
            return
        # удаляем из диспетчера
        TASK_MANAGER.remove_task(self.task)
        # (а) слот стеллажа
        if self.task.task_type in ("unload", "pickup_shelf") and self.task.shelf:
            self.task.shelf.free_reservation(self.task.cargo_id)

        # (а.1) если это pickup_shelf и мы отмениваем задачу (waypoint недостижим
        #      или диспетчер сбросил), то нужно вернуть грузу state="stored"
        #      иначе он навсегда останется в reserved и никогда не попадёт в кандидаты.
        if self.task.task_type == "pickup_shelf" and self.task.cargo_id is not None:
            cargo = world.CARGOS.get(self.task.cargo_id)
            if cargo and cargo.state == "reserved":
                cargo.state = "stored"
                cargo.obj.color = CARGO_STORED_COLOR
        # (б) зона выгрузки
        if self.task.task_type == "unload_zone" and self.unload_zone_cell:
            world.UNLOAD_ZONE_OCCUPIED.discard(self.unload_zone_cell)
            self.unload_zone_cell = None
        # (в) резерв груза
        if self.task.task_type == "load" and self.task.cargo_id:
            cg = world.CARGOS.get(self.task.cargo_id)
            if cg and cg.state == "reserved":
                cg.set_free()
        # помечаем закрытой
        self.task.active = False

    # --- NN+2-opt ---
    def assign_path(self, goal: Cell, force: bool = False):
        """
        Строит маршрут до goal и переводит робота в нужное состояние.

        • Primitive – прямой вызов A*; при недостижимости – снимает задачу.
        • NN+2-opt – если waypoint недостижим:
            – для пакета (future_waypoints) пропускает этот сегмент;
            – для основной задачи – снимает её, чтобы диспетчер мог переназначить.
        """
        # выбираем планировщик
        if cfg.algorithm == "Primitive":
            path = RoutePlanner.plan_single(self, goal)
            if path is None:
                logging.warning(
                    f"Тик: {SimStats.ticks}. [R{self.robot_id}] путь до {goal} не найден – задача отменена"
                )
                self.clear_task()
                self.state, self.body.color = "Ожидание", ROBOT_COLOR
                self._draw_route_remaining()
                return
        else:  # NN+2-opt
            path = RoutePlanner.path_a_star(self.cell, goal, self)
            # для pickup_shelf: если первый access недостижим, попробуем альтернативный
            if path is None and self.task and self.task.task_type == "pickup_shelf":
                # берём все возможные access-cell для этого груза
                cargo = world.CARGOS.get(self.task.cargo_id)
                if cargo:
                    for alt in access_cells_for_stored(cargo):
                        if alt != goal:
                            alt_path = RoutePlanner.path_a_star(self.cell, alt, self)
                            if alt_path is not None:
                                # переключаемся на альтернативную цель
                                self.task.goal_cell = alt
                                self.pickup_target = (
                                    alt, self.task.shelf,
                                    self.task.shelf_level, self.task.shelf_slot
                                )
                                path = alt_path
                                break
            # если после попытки альтернативы всё ещё нет пути — дальше по старому сценарию
            if path is None:
                logging.warning(
                    f"Тик: {SimStats.ticks}. [R{self.robot_id}] waypoint {goal} недостижим"
                )
                if self.future_waypoints:
                    # пропускаем этот сегмент пакета
                    self._complete_current_task()
                    if self.future_waypoints:
                        self.assign_task(self.future_waypoints.pop(0))
                    else:
                        self.state, self.body.color = "Ожидание", ROBOT_COLOR
                else:
                    # основная задача: снимаем, чтобы диспетчер переназначил
                    self.clear_task()
                    self.state, self.body.color = "Ожидание", ROBOT_COLOR
                return

        # маршрут найден (в том числе len(path)==0)
        self.path, self.path_goal = path, goal

        # уже на месте
        if not path:
            self._handle_arrival()
            return

        # обычное движение
        self.state, self.body.color = "В движении", ROBOT_COLOR
        self.stuck_ticks = self.wait_ticks = 0
        self._draw_route_remaining()

        # статистика
        SimStats.route_cnt       += 1
        SimStats.total_route_len += len(self.path)
        SimStats.max_route_len    = max(SimStats.max_route_len, len(self.path))

    # --- вспомогательное ---
    def _handle_arrival(self):
        """Логика, выполняемая когда робот уже стоит на целевой клетке."""
        if self.task and self.task.task_type == "load":
            cargo = world.CARGOS.get(self.task.cargo_id)
            if cargo and cargo.state == "free":
                cargo.set_reserved()
                self.state, self.busy_to_tick = "Погрузка", world.TICK_COUNTER + LOAD_TIME_TICKS
                self.cargo_id, cargo.cell = cargo.id, self.cell
            else:
                self.clear_task()
                self.state, self.body.color = "Ожидание", ROBOT_COLOR

        elif self.task and self.task.task_type == "unload":
            level = self.task.shelf_level
            self.unload_target = (self.path_goal, self.task.shelf, level,
                                  self.task.shelf_slot)
            self.state, self.busy_to_tick = "Выгрузка", world.TICK_COUNTER + UNLOAD_TIME_BASE + level

        elif self.task and self.task.task_type == "pickup_shelf":
            level = self.task.shelf_level
            self.pickup_target = (self.path_goal, self.task.shelf, level,
                                  self.task.shelf_slot)
            self.state, self.busy_to_tick = ("Погрузка со стеллажа",
                                             world.TICK_COUNTER + UNLOAD_TIME_BASE + level)

        elif self.task and self.task.task_type == "unload_zone":
            self.unload_zone_cell = self.path_goal
            self.state, self.busy_to_tick = ("Выгрузка в зоне",
                                             world.TICK_COUNTER + UNLOAD_ZONE_TIME_TICKS)

        elif self.task and self.task.task_type == "recharge":
            self.state, self.busy_to_tick = ("Зарядка",
                                             world.TICK_COUNTER + CHARGE_TIME_TICKS)
            self.charging_ticks_left = CHARGE_TIME_TICKS

        else:
            self.state, self.body.color = "Ожидание", ROBOT_COLOR

        self._draw_route_remaining()

    def _draw_route_remaining(self):
        """Визуализирует путь маршрута."""
        self._clear_route()
        self.route_curve.append(cell_to_world(self.cell))
        for c in self.path:
            self.route_curve.append(cell_to_world(c))
            
    def _clear_route(self) -> None:
        """
        Полностью удаляет визуальный маршрут робота.
        Используем отдельный curve-объект вместо повторного clear(),
        потому что VPython оставляет «фантомные» сегменты.
        """
        self.route_curve.visible = False
        self.route_curve = curve(
            canvas=world.MAIN_SCENE,
            radius=GRID_LINE_THICKNESS,
            color=self.route_color
        )

    def get_next_direction(self) -> Optional[str]:
        """Определяет направление следующего шага робота."""
        if self.state not in ("В движении", "Замедлен") or not self.path:
            return None
        cx, cz = self.cell
        nx, nz = self.path[0]
        dx, dz = nx - cx, nz - cz
        return DIR_TO_NAME.get((dx, dz), None)

    def _update_known_dynamic_obstacles(self):
        """Обновляет знание о динамических препятствиях вокруг робота."""
        self.known_dynamic_obstacles = set()
        cx, cz = self.cell
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dz == 0:
                    continue
                nb = (cx + dx, cz + dz)
                if nb in world.DYNAMIC_OBSTACLES:
                    self.known_dynamic_obstacles.add(nb)
        if self.known_dynamic_obstacles:
            self.slow_until = max(self.slow_until, world.TICK_COUNTER + SLOW_TICKS)

    def propose_next(self, occupied: Set[Cell]):
        """
        Выбор действия робота на текущий тик:
          • актуализируем динамические препятствия;
          • учитываем «замедление» (шаг через тик);
          • при необходимости перепланируем маршрут;
          • формируем заявку на следующую клетку (world.PROPOSED_CELLS).
        """

        # --- 0. всегда обновляем карту динамических препятствий ---
        self._update_known_dynamic_obstacles()
        
        # --- 1. уступаем дорогу стоящим роботам ---
        if (self.task is None
                and not self.future_waypoints
                and self.state == "Ожидание"):
            for other in world.ROBOTS:
                if other is self or not other.path:
                    continue
                # если сосед планирует шаг на мою клетку
                if other.path[0] == self.cell:
                    # ищем любую примыкающую свободную клетку
                    for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nb = (self.cell[0] + dx, self.cell[1] + dz)
                        if not (0 <= nb[0] < GRID_SIZE and 0 <= nb[1] < GRID_SIZE):
                            continue
                        if nb in world.STATIC_OBSTACLES or nb in world.OCCUPIED_NOW:
                            continue
                        # временно едем в сторону
                        self.path = [nb]
                        self.path_goal = nb
                        self.state, self.body.color = "В движении", ROBOT_COLOR
                        self.stuck_ticks = self.wait_ticks = 0
                        self._draw_route_remaining()
                        return

        # --- 2. «Замедлен»: двигаемся через тик ---
        if self.state in ("В движении", "Замедлен") and self._is_slowed():
            if (world.TICK_COUNTER % 2) != (self.robot_id % 2):
                return

        # --- 3. заняты погруз-/выгруз-операцией ---
        if self.busy_to_tick > world.TICK_COUNTER:
            return

        # --- 4. есть задача, но маршрут потерян – пытаемся пересчитать ---
        if self.task and not self.path:
            if TASK_MANAGER._is_task_valid(self, self.task):
                self.assign_path(self.task.goal_cell, force=True)
                if not self.path:          # всё ещё нет – остаёмся в ожидании
                    self.state      = "Ожидание"
                    self.body.color = ROBOT_COLOR
                else:                      # маршрут найден – едем
                    self.state      = "В движении"
                    self.body.color = ROBOT_COLOR
                return
            else:
                # задача устарела – сбрасываем
                self.clear_task()
                self.state      = "Ожидание"
                self.body.color = ROBOT_COLOR
                return

        # --- 5. head-to-head ожидание ---
        if hasattr(self, "head_to_head_wait") and self.head_to_head_wait > world.TICK_COUNTER:
            return
        if hasattr(self, "head_to_head_wait") and self.head_to_head_wait <= world.TICK_COUNTER:
            del self.head_to_head_wait

        # --- 6. нет маршрута / ещё не пришло время шага ---
        if world.TICK_COUNTER < self.next_cell_at or not self.path:
            if (not self.path
                    and self.state not in ("Ожидание", "Выгрузка",
                                           "Погрузка", "Погрузка со стеллажа",
                                           "Выгрузка в зоне")):
                self.state      = "Ожидание"
                self.body.color = ROBOT_COLOR
            return

        target = self.path[0]

        # --- 7. head-to-head антиколлизия ---
        for other in world.ROBOTS:
            if other is self or not other.path:
                continue
            if other.path[0] == self.cell and target == other.cell:
                if self.robot_id > other.robot_id:
                    self.head_to_head_wait = world.TICK_COUNTER + 1
                    return
                break  # младший id – приоритет движения

        # --- 8. обычная блокировка ---
        blocked = (
            target in occupied or
            target in world.STATIC_OBSTACLES or
            target in self.known_dynamic_obstacles or
            is_cell_blocked_for(self, target)
        )
        if blocked:
            self.stuck_ticks += 1
            if self.stuck_ticks > SMART_WAIT_TICKS:
                # пробуем перепланировать, если задача ещё валидна
                if self.task and TASK_MANAGER._is_task_valid(self, self.task):
                    self.assign_path(self.path_goal, force=True)
                else:
                    self.clear_task()
                    self.state      = "Ожидание"
                    self.body.color = ROBOT_COLOR
                self.stuck_ticks = 0
            self.next_cell_at += 1
            return

        # --- 9. всё хорошо – предлагаем клетку ---
        self.stuck_ticks = 0
        world.PROPOSED_CELLS.setdefault(target, []).append(self)

    def _is_slowed(self) -> bool:
        """
        True  → робот сейчас в состоянии «Замедлен»  
        False → обычное движение или замедление неактуально

        Замедление имеет смысл ТОЛЬКО во время движения по маршруту.
        В остальных состояниях (Ожидание, Погрузка, Выгрузка …)
        оно игнорируется, чтобы робот мог продолжать работу и получать
        новые задачи.
        """
        # если робот не движется – замедление не применяется
        if self.state not in ("В движении", "Замедлен"):
            return False

        if self.slow_until > world.TICK_COUNTER:
            # период замедления ещё длится
            if self.state != "Замедлен":
                self.state      = "Замедлен"
                self.body.color = SLOW_STATE_COLOR
            return True
        else:
            # время замедления прошло
            if self.state == "Замедлен":
                self.state      = "В движении"
                self.body.color = ROBOT_COLOR
            return False

    # --- stack utilities (multi-capacity) ---
    def _reindex_stack(self):
        """Переукладывает «стопку» после снятия/добавления ящика."""
        for idx, cid in enumerate(self.carried):
            cargo = world.CARGOS.get(cid)
            if cargo and cargo.state == "on_robot":
                cargo.update_on_robot(self, idx)

    def _remove_from_stack(self, cargo_id: int) -> bool:
        """Удаляет указанный ящик из self.carried; True, если найден."""
        if cargo_id not in self.carried:
            return False
        self.carried.remove(cargo_id)
        self._reindex_stack()
        return True

    def _complete_current_task(self):
        """
        Закрывает self.task **без** очистки future_waypoints.

        • снимает клетку выгруз-зоны, если была занята;
        • удаляет задачу из TASK_MANAGER.
        """
        if not self.task:
            return
        if self.task.task_type == "unload_zone" and self.unload_zone_cell:
            world.UNLOAD_ZONE_OCCUPIED.discard(self.unload_zone_cell)
            self.unload_zone_cell = None
        TASK_MANAGER.remove_task(self.task)
        self.task.active = False
        self.task = None
        
    # --- unload-zone redirect ---
    def _switch_to_unload_zone(self, cargo_id: int) -> bool:
        """
        Отменяет текущую выгрузку на стеллаж и переназначает
        задачу 'unload_zone' для указанного cargo_id.

        Возвращает True, если удалось найти свободную клетку зоны.
        """
        # приоритет – текущая позиция, если она в зоне выгрузки
        if (self.cell in unload_zone_cells()
                and self.cell not in world.UNLOAD_ZONE_OCCUPIED):
            cell = self.cell
        else:
            cell = find_free_unload_zone_cell()
        if cell is None:                     # в зоне нет места
            return False

        world.UNLOAD_ZONE_OCCUPIED.add(cell)
        self.clear_task()                    # освободит резерв слота
        self.unload_zone_cell = cell
        self.assign_task(Task("unload_zone", cell, cargo_id=cargo_id))
        return True

    def confirm_move(self, allowed: bool):
        """Делает один шаг по маршруту (если разрешено) и проверяет триггеры событий."""
        if self.busy_to_tick > world.TICK_COUNTER:
            return

        # --- нет разрешения или пути ---
        if not allowed or not self.path:
            self.next_cell_at += 1
            if not self.path and self.state not in ("Ожидание", "Выгрузка", "Погрузка", "Выгрузка в зоне"):
                self.state = "Ожидание"
                self.body.color = ROBOT_COLOR
                self._draw_route_remaining()
            return

        # ---- двигаемся ---
        SimStats.cells_moved += 1 
        self.cell = self.path.pop(0)
        self.body.pos = cell_to_world(self.cell)
        self.label.pos = self.body.pos + vector(0, ROBOT_SIZE.y / 2 + 0.01, 0)
        self.next_cell_at = world.TICK_COUNTER + 1
        self._draw_route_remaining()
        self._update_known_dynamic_obstacles()
        self.stuck_ticks = 0
        self.wait_ticks = 0
        self.body.color = SLOW_STATE_COLOR if self._is_slowed() else ROBOT_COLOR

        # --- Погрузка ---
        # Робот может начать погрузку ТОЛЬКО если:
        #   • у него есть активная задача типа  load;
        #   • груз под ним ─ именно тот, что указан в задаче.
        if (self.state in ("В движении", "Ожидание")
                and self.cargo < self.capacity
                and is_cell_in_load_zone(self.cell)
                and self.task
                and self.task.task_type == "load"):
            cargo_id_here = find_free_cargo_on_cell(self.cell)
            if cargo_id_here is not None and cargo_id_here == self.task.cargo_id:
                # Если по какой-то причине груз ещё «free», резервируем его
                if world.CARGOS[cargo_id_here].state == "free":
                    world.CARGOS[cargo_id_here].set_reserved()

                self.state        = "Погрузка"
                self.busy_to_tick = world.TICK_COUNTER + LOAD_TIME_TICKS
                self.cargo_id     = cargo_id_here
                world.CARGOS[cargo_id_here].cell = self.cell
                return

        # --- Выгрузка на полку ---
        if self.unload_target:
            tgt_cell, shelf, level, slot = self.unload_target
            if self.cell == tgt_cell and self.state != "Выгрузка":
                self.state = "Выгрузка"
                self.unload_ticks_left = UNLOAD_TIME_BASE + level
                self.busy_to_tick = world.TICK_COUNTER + self.unload_ticks_left

        # --- Выгрузка в ЗОНУ ---
        if self.unload_zone_cell and self.cell == self.unload_zone_cell and self.state != "Выгрузка в зоне":
            self.state = "Выгрузка в зоне"
            self.unload_zone_ticks_left = UNLOAD_ZONE_TIME_TICKS
            self.busy_to_tick = world.TICK_COUNTER + UNLOAD_ZONE_TIME_TICKS
            
        # --- Забор со стеллажа ---
        if self.pickup_target:
            tgt_cell, shelf, level, slot = self.pickup_target
            if self.cell == tgt_cell:
                # --- уже переполнен: пропускаем этот PICK ---
                if self.cargo >= self.capacity:
                    logging.warning(f"Тик: {SimStats.ticks}. [R{self.robot_id}] переполнен — пропускаю PICK со стеллажа")
                    self.pickup_target = None
                    self.clear_task()
                    # удаляем все последующие Pick-waypoints
                    while (self.future_waypoints and
                           self.future_waypoints[0].task_type in ("load", "pickup_shelf")):
                        self.future_waypoints.pop(0)
                    # сразу берём следующий Way-point (если есть)
                    if self.future_waypoints:
                        self.assign_task(self.future_waypoints.pop(0))
                    else:
                        self.state = "Ожидание"
                    return
                # --- штатный переход в «Погрузка со стеллажа» ---
                if self.state != "Погрузка со стеллажа":
                    self.state = "Погрузка со стеллажа"
                    self.pickup_ticks_left = UNLOAD_TIME_BASE + level
                    self.busy_to_tick = world.TICK_COUNTER + self.pickup_ticks_left

        # --- зарядка ---
        if (self.task and self.task.task_type == "recharge"
                and self.cell == self.task.goal_cell
                and self.state != "Зарядка"):
            self.state = "Зарядка"
            self.charging_ticks_left = CHARGE_TIME_TICKS
            self.busy_to_tick = world.TICK_COUNTER + CHARGE_TIME_TICKS
            
        # --- путь закончился ---
        if not self.path and self.state in ("В движении", "Замедлен"):
            self.state = "Ожидание"
            self.body.color = ROBOT_COLOR
            self._clear_route()
            self.path_goal = None

    def remove(self):
        """Удаляет робота со сцены."""
        for obj in (self.body, self.label, self.route_curve):
            obj.visible = False

    def try_pickup_cargo(self):
        """Завершает операцию 'Погрузка' и планирует следующий шаг."""
        if self.state != "Погрузка" or self.cargo_id is None:
            return
        if world.TICK_COUNTER < self.busy_to_tick:
            return

        cargo = world.CARGOS.get(self.cargo_id)
        if cargo is None:                      # ящик исчез
            self.clear_task()
            self.state = "Ожидание"
            return

        # --- кладём ящик на робота ---
        cargo.set_on_robot(self)
        cargo.cell = None
        self.carried.append(cargo.id)
        logging.info(f"Тик: {SimStats.ticks}. [R{self.robot_id}] взял груз {cargo.id}")

        self._complete_current_task()          # task-load выполнена
        self.busy_to_tick = 0
        self.next_cell_at = world.TICK_COUNTER
        self.cargo_id = None
        self.state = "Ожидание"

        # --- NN+2-opt: продолжаем пакет Waypoints ---
        if self.future_waypoints:
            # если вместимость ещё не исчерпана – берём следующий Pick
            if self.cargo < self.capacity:
                nxt = self.future_waypoints[0]
            else:                       # стопка уже полная – пропускаем Pick
                while self.future_waypoints and \
                      self.future_waypoints[0].task_type in ("load", "pickup_shelf"):
                    self.future_waypoints.pop(0)
                nxt = self.future_waypoints[0] if self.future_waypoints else None

            if nxt:
                self.assign_task(self.future_waypoints.pop(0))
                return

        # --- Primitive-логика (или NN-fallback) ---
        requested_inside = any(cid in world.UNLOAD_REQUESTS for cid in self.carried)
        free_nearby      = has_nearby_free_cargo(self, NEAR_CARGO_DIST)

        if requested_inside:
            if self.cargo == self.capacity or not free_nearby:
                assign_unload_zone_tasks()
            else:
                assign_robot_load_tasks()
        else:
            if self.cargo == self.capacity or not free_nearby:
                assign_robot_unload_tasks()
            else:
                assign_robot_load_tasks()

    def try_finish_unload(self):
        """Завершает выгрузку одного ящика на полку или переназначает в зону."""
        if self.state != "Выгрузка" or not self.unload_target:
            return
        if world.TICK_COUNTER < self.busy_to_tick or not self.task:
            return

        tgt_cell, shelf, level, slot = self.unload_target
        if self.cell != tgt_cell:
            return

        cargo_id = self.task.cargo_id

        # ── груз внезапно запрошен зоной выгрузки ─────────────────────
        if cargo_id in world.UNLOAD_REQUESTS:
            logging.info(f"Тик: {SimStats.ticks}. [R{self.robot_id}] {cargo_id} запрошен зоной – "
                         f"отмена выгрузки на полку")
            # сбрасываем состояние выгрузки и переводим в unload_zone
            self.state = "Ожидание"
            self.unload_target = None
            self.busy_to_tick = 0
            if self._switch_to_unload_zone(cargo_id):
                return                   # новая задача уже назначена
            # если места нет – вернёмся позже
            return

        # --- штатная выгрузка на полку ---
        if not self._remove_from_stack(cargo_id):
            logging.warning(f"Тик: {SimStats.ticks}. [R{self.robot_id}] ожидаемый груз {cargo_id} не найден")
            return

        shelf.store_cargo(cargo_id, level, slot)
        logging.info(f"Тик: {SimStats.ticks}. [R{self.robot_id}] выгрузил {cargo_id} на полку")

        self._complete_current_task()     # освобождаем слот/задачу
        self.unload_target = None
        self.busy_to_tick  = 0
        self._clear_route()
        self.path_goal = None
        self.state = "Ожидание"

        # --- решаем, что делать дальше ---
        if any(cid in world.UNLOAD_REQUESTS for cid in self.carried):
            assign_unload_zone_tasks()
        elif self.carried:
            assign_robot_unload_tasks()

    def try_finish_unload_zone(self):
        """Доставляет запрошенный груз в зону выгрузки."""
        if self.state != "Выгрузка в зоне" or world.TICK_COUNTER < self.busy_to_tick:
            return
        if not self.task:
            return

        cid = self.task.cargo_id
        if not self._remove_from_stack(cid):
            logging.warning(f"Тик: {SimStats.ticks}. [R{self.robot_id}] запрошенный груз {cid} отсутствует на роботе")
            return

        if cid in world.CARGOS:
            world.CARGOS[cid].remove()
            del world.CARGOS[cid]
            SimStats.zone_total += 1
        world.UNLOAD_REQUESTS.discard(cid)
        logging.info(f"Тик: {SimStats.ticks}. [R{self.robot_id}] доставил груз {cid} в Unload-Zone")

        self._complete_current_task()

        self.busy_to_tick = 0
        self._clear_route()
        self.path_goal = None
        self.state = "Ожидание"

        if any(c in world.UNLOAD_REQUESTS for c in self.carried):
            assign_unload_zone_tasks()
        elif self.carried:
            assign_robot_unload_tasks()

    def try_finish_pickup_shelf(self):
        """Завершает забор груза со стеллажа и корректно завершает задачу."""
        # --- ещё не истекло время операции ---
        if self.state != "Погрузка со стеллажа" or world.TICK_COUNTER < self.busy_to_tick:
            return

        # --- цель могла исчезнуть во время ожидания ---
        if self.pickup_target is None:
            self.state = "Ожидание"
            self.busy_to_tick = 0
            return

        tgt_cell, shelf, level, slot = self.pickup_target

        # ──────────────────────────────────────────────────────────────────
        # 1. Робот уже переполнен – Pick пропускаем, но ВСЁ ЧИСТИМ АККУРАТНО
        # ──────────────────────────────────────────────────────────────────
        if self.cargo >= self.capacity:
            logging.warning(
                f"Тик: {SimStats.ticks}. [R{self.robot_id}] переполнен — пропускаю PICK со стеллажа"
            )

            # снимаем только текущую задачу (slot reservation уже внутри)
            self._complete_current_task()

            # ---------- освобождаем все будущие Pick/Drop по «лишним» грузам ----------
            keep_ids = set(self.carried)              # то, что уже на роботе
            new_fw: List[Task] = []
            while self.future_waypoints:
                task = self.future_waypoints.pop(0)

                # задачи для уже поднятых ящиков оставляем
                if task.cargo_id in keep_ids:
                    new_fw.append(task)
                    continue

                # --- освобождаем всё, что было зарезервировано под этот груз ---
                if task.task_type in ("load", "pickup_shelf"):
                    cg = world.CARGOS.get(task.cargo_id)
                    if cg and cg.state == "reserved":
                        # возвращаем обычное «stored», чтобы груз снова попал в кандидаты
                        cg.state = "stored"
                        cg.obj.color = CARGO_STORED_COLOR
                    if task.task_type == "pickup_shelf" and task.shelf:
                        task.shelf.free_reservation(task.cargo_id)

                elif task.task_type == "unload_zone":
                    world.UNLOAD_ZONE_OCCUPIED.discard(task.goal_cell)

                elif task.task_type == "unload" and task.shelf:
                    task.shelf.free_reservation(task.cargo_id)
                # (сам Task не добавляем в новую очередь)

            # возвращаем обратно «нужные» Way-points (обычно это один Drop)
            self.future_waypoints.extend(new_fw)

            self.pickup_target = None
            self.busy_to_tick = 0

            # если ещё остались Way-points – берём первый
            if self.future_waypoints:
                self.assign_task(self.future_waypoints.pop(0))
            else:
                self.state = "Ожидание"
            return

        # ──────────────────────────────────────────────────────────────────
        # 2. Штатный забор груза
        # ──────────────────────────────────────────────────────────────────
        cargo_id = shelf.occupied[level][slot]
        if cargo_id is None:
            logging.warning(
                f"Тик: {SimStats.ticks}. [R{self.robot_id}] слот пуст при заборе"
            )
            self._complete_current_task()
        else:
            # снимаем ящик
            shelf.remove_cargo(cargo_id)
            SimStats.shelf_current -= 1

            cargo = world.CARGOS[cargo_id]
            cargo.set_on_robot(self)
            cargo.shelf_ref = None
            cargo.shelf_level = cargo.shelf_slot = None
            self.carried.append(cargo_id)
            logging.info(
                f"Тик: {SimStats.ticks}. [R{self.robot_id}] забрал груз {cargo_id} со стеллажа"
            )

            self._complete_current_task()     # PICK завершён

        # ---------- убираем временные флаги ----------
        self.pickup_target = None
        self.busy_to_tick = 0

        # ──────────────────────────────────────────────────────────────────
        # 3. Продолжаем NN-маршрут (или переходим к выгрузке)
        # ──────────────────────────────────────────────────────────────────
        if self.task is None:                 # нет активной задачи
            # если вместимость кончилась – чистим лишние Pick как выше
            while (self.future_waypoints and
                   self.cargo >= self.capacity and
                   self.future_waypoints[0].task_type in ("load", "pickup_shelf")):
                task = self.future_waypoints.pop(0)
                # освобождение тех же ресурсов, что и в блоке (1)
                if task.task_type == "load" and task.cargo_id:
                    cg = world.CARGOS.get(task.cargo_id)
                    if cg and cg.state == "reserved":
                        cg.state = "stored"
                        cg.obj.color = CARGO_STORED_COLOR
                elif task.task_type == "pickup_shelf" and task.shelf:
                    task.shelf.free_reservation(task.cargo_id)

            if self.future_waypoints:
                self.assign_task(self.future_waypoints.pop(0))
            else:
                self.state = "Ожидание"

    def try_finish_recharge(self):
        """Снимает робот с зарядки и продолжает NN-маршрут, если он был."""
        if self.state != "Зарядка" or world.TICK_COUNTER < self.busy_to_tick:
            return

        self.charging_ticks_left = 0
        self.want_recharge = False
        self.clear_task()              # снимет задачу recharge
        self.busy_to_tick = 0
        logging.info(f"Тик: {SimStats.ticks}. [R{self.robot_id}] завершил зарядку")

        # --- NN+2-opt ---
        if self.future_waypoints:
            self.assign_task(self.future_waypoints.pop(0))
        else:
            self.state = "Ожидание"

# --- Логика грузов ---
def find_free_cargo_on_cell(cell: Cell) -> Optional[int]:
    """Возвращает id свободного или зарезервированного груза на ячейке."""
    for cid, cargo in world.CARGOS.items():
        if cargo.cell == cell and cargo.state in ("free", "reserved"):
            return cid
    return None

# --- multi_capacity helpers ---
def nearest_free_cargo(robot: "Robot",
                       max_dist: int = NEAR_CARGO_DIST) -> Optional["Cargo"]:
    """
    Ближайший груз в состоянии 'free', находящийся НА ЯЧЕЙКЕ (cell != None),
    достижимый роботом и не дальше max_dist.
    """
    best, best_d = None, 1e9
    for cargo in world.CARGOS.values():
        if cargo.state != "free" or cargo.cell is None:
            continue
        d = abs(robot.cell[0] - cargo.cell[0]) + abs(robot.cell[1] - cargo.cell[1])
        if d <= max_dist and d < best_d and is_cell_reachable(robot, cargo.cell):
            best, best_d = cargo, d
    return best

def has_nearby_free_cargo(robot: "Robot",
                          max_dist: int = NEAR_CARGO_DIST) -> bool:
    """
    True, если в пределах max_dist есть ДОСТИЖИМЫЙ свободный груз *или*
    запрошенный груз на полке (учитываем расстояние до access-ячейки
    + уровень полки).
    """
    if nearest_free_cargo(robot, max_dist):
        return True

    for cg in world.CARGOS.values():
        if cg.state != "stored" or cg.id not in world.UNLOAD_REQUESTS:
            continue
        for ac in access_cells_for_stored(cg):
            d = abs(robot.cell[0]-ac[0]) + abs(robot.cell[1]-ac[1]) + cg.shelf_level
            if d <= max_dist and is_cell_reachable(robot, ac):
                return True
    return False

def update_cargos_on_robots():
    """Обновляет координаты всех грузов, находящихся на роботах."""
    for rob in world.ROBOTS:
        for idx, cid in enumerate(rob.carried):
            cargo = world.CARGOS.get(cid)
            if cargo and cargo.state == "on_robot":
                cargo.update_on_robot(rob, idx)

def assign_recharge_tasks():
    """Выдаёт задачу 'recharge' роботам, помеченным флагом want_recharge."""
    for rob in world.ROBOTS:
        if not rob.want_recharge:
            continue

        # груз нужно сначала выгрузить полностью
        if rob.cargo > 0:
            continue

        # если висит неподходящая задача – снимаем
        if rob.task and rob.task.task_type not in ("unload", "unload_zone", "recharge"):
            rob.clear_task()

        if rob.task:            # ещё заняты чем-то важным
            continue

        park_cell = world.PARKING_ZONES[rob.robot_id - 1]
        if not is_cell_reachable(rob, park_cell):
            continue  # подождём, если проход закрыт

        rob.assign_task(Task("recharge", park_cell))
        

# --- ЗАДАЧА PICKUP_SHELF  (для запрошенных грузов на полках) ---
def assign_pickup_shelf_tasks():
    """
    Выдаёт роботу задачу «pickup_shelf» для груза, запрошенного зоной выгрузки
    и лежащего на полке.  
    ▸ **NN+2-opt fix**: вместе с PICK сразу формируем Way-point выгрузки
      в Unload-Zone, чтобы робот не остался без дальнейших задач.
    """
    for rob in world.ROBOTS:
        # робот должен быть полностью свободен
        if (rob.want_recharge or rob.future_waypoints or rob.task or
                rob.state != "Ожидание" or rob.cargo >= rob.capacity):
            continue

        # кандидаты – запрошенные грузы, которые ещё лежат на полках
        cand = [c for c in world.CARGOS.values()
                if c.id in world.UNLOAD_REQUESTS and c.state == "stored"]

        if not cand:
            continue

        # выбираем пару (cargo, access_cell) с минимальной манхэттен-дистанцией
        best, best_cell, best_d = None, None, 1_000_000
        for cg in cand:
            for cell in access_cells_for_stored(cg):
                if not is_cell_reachable(rob, cell):
                    continue
                d = abs(rob.cell[0] - cell[0]) + abs(rob.cell[1] - cell[1])
                if d < best_d:
                    best, best_cell, best_d = cg, cell, d

        if best is None:
            continue

        # резервируем груз, чтобы его не перехватили
        best.set_reserved()

        # --- 1.  формируем задачу PICK ---
        pick_task = Task(
            "pickup_shelf",
            best_cell,
            cargo_id   = best.id,
            shelf      = best.shelf_ref,
            shelf_level= best.shelf_level,
            shelf_slot = best.shelf_slot
        )

        # --- 2.  формируем Way-point выгрузки  (только NN+2-opt) --- 
        drop_task = None
        if cfg.algorithm == "NN+2-opt":
            cell = find_free_unload_zone_cell()
            if cell:                              # место есть – резервируем
                world.UNLOAD_ZONE_OCCUPIED.add(cell)
                drop_task = Task("unload_zone", cell, cargo_id=best.id)

        #  --- 3.  заносим задачи роботу --- 
        if drop_task:
            # очередь Way-points:  PICK → DROP
            rob.future_waypoints.clear()
            rob.future_waypoints.append(drop_task)

        rob.assign_task(pick_task)                # стартуем PICK

def assign_robot_load_tasks():
    """
    Выдаёт задачу загрузки ближайшего груза.

    ─ Приоритеты ─
      1. ЛЮБОЙ груз из world.UNLOAD_REQUESTS (на полу или на полке) – по
         кратчайшей «стоимости»:  Manh-дистанция + уровень_полки
         (уровень учитывается как доп. 1-клетка времени погрузки).
      2. Обычные «free»-грузы из зоны погрузки.

    Правила те же, что были раньше (робот свободен, не переполнен и т.д.).
    """
    for rob in world.ROBOTS:
        # --- роботу сейчас не до загрузки ---
        if rob.want_recharge or rob.future_waypoints:
            continue
        if not (rob.state == "Ожидание" and rob.task is None):
            continue
        if rob.cargo >= rob.capacity:
            continue

        # --- 1. КАНДИДАТЫ   (dist, cargo, pick_cell, meta…) --- 
        candidates: List[Tuple[int, Cargo, Cell, str, tuple]] = []

        # --- а)  запрошенные на полу --- 
        for cg in world.CARGOS.values():
            if cg.id not in world.UNLOAD_REQUESTS or cg.state != "free" or cg.cell is None:
                continue
            d = abs(rob.cell[0] - cg.cell[0]) + abs(rob.cell[1] - cg.cell[1])
            candidates.append((d, cg, cg.cell, "load", ()))

        # --- б)  запрошенные на полках --- 
        for cg in world.CARGOS.values():
            if cg.id not in world.UNLOAD_REQUESTS or cg.state != "stored":
                continue
            for acell in access_cells_for_stored(cg):
                d = (abs(rob.cell[0]-acell[0]) + abs(rob.cell[1]-acell[1])
                     + cg.shelf_level)              # уровень = доп. стоимость
                candidates.append((d, cg, acell, "pickup_shelf",
                                   (cg.shelf_ref, cg.shelf_level, cg.shelf_slot)))

        # --- в)  обычные free-грузы --- 
        for cg in world.CARGOS.values():
            if cg.state != "free" or cg.for_unload_zone or cg.cell is None:
                continue
            d = abs(rob.cell[0] - cg.cell[0]) + abs(rob.cell[1] - cg.cell[1])
            # если уже везём груз – берём только «близкие»
            if rob.cargo > 0 and d > NEAR_CARGO_DIST:
                continue
            candidates.append((d + 50_000, cg, cg.cell, "load", ()))
            # ↑ обычным грузам добавляем большой сдвиг, чтобы они
            #   проигрывали любому «requested» даже более далёкому.

        if not candidates:
            continue

        # --- 2.  ВЫБИРАЕМ ЛУЧШЕГО  (с наименьшей стоимостью и достижимого) --- 
        candidates.sort(key=lambda t: t[0])
        chosen = None
        for d, cg, cell, kind, meta in candidates:
            if not is_cell_reachable(rob, cell):
                continue
            chosen = (cg, cell, kind, meta)
            break

        if chosen is None:
            continue

        cargo, cell, kind, meta = chosen
        cargo.set_reserved()

        if kind == "load":
            rob.assign_task(Task("load", cell, cargo_id=cargo.id))
        else:  # pickup_shelf
            shelf, lvl, slot = meta
            rob.assign_task(Task("pickup_shelf", cell, cargo_id=cargo.id,
                                 shelf=shelf, shelf_level=lvl, shelf_slot=slot))
        rob.cargo_id = cargo.id

# --- NN+2-opt ---
def collect_candidate_waypoints(robot: "Robot") -> bool:
    """
    Формирует NN-пакет Pick/Drop-задач для `robot`.

    Ключевые изменения:
      • допускаем пакет даже из одного груза;
      • слот полки выбираем относительно точки PICK, а не исходного
        положения робота – получается ближайший стеллаж;
      • добавлена защитная проверка: если итоговый список Waypoints
        пуст – функция возвращает False, не создавая задачу (исправляет
        IndexError: pop from empty list).
    """
    if (cfg.algorithm != "NN+2-opt"
            or robot.cargo != 0
            or robot.want_recharge
            or robot.task
            or robot.future_waypoints):
        return False

    reserved_unload_cells: List[Cell] = []

    # ---------- кандидаты PICK ----------
    cand: List[Cargo] = []

    # 1. свободные на зоне погрузки
    cand.extend([c for c in world.CARGOS.values() if c.state == "free"])

    # 2. «запрошенные» на полках
    cand.extend([c for c in world.CARGOS.values()
                 if c.state == "stored" and c.id in world.UNLOAD_REQUESTS])

    if not cand:
        return False

    # --------- сортировка по дистанции ----------
    def _dist(cg: Cargo) -> int:
        """A*-длина от робота до предполагаемой PICK-точки."""
        if cg.shelf_ref is None:      # на полу
            pick = cg.cell
        else:                         # на полке
            ac = [cl for cl in access_cells_for_stored(cg)]
            if not ac:
                return float('inf')
            pick = min(ac, key=lambda cl: RoutePlanner._astar_dist(robot.cell, cl))
        return RoutePlanner._astar_dist(robot.cell, pick)

    cand.sort(key=_dist)
    cand = cand[:min(robot.capacity, MAX_POINTS_NN2OPT // 2)]

    cargo_infos: List[Dict] = []
    for cg in cand:
        # PICK-cell
        if cg.shelf_ref is None:
            pick_cell = cg.cell
        else:
            ac = [cl for cl in access_cells_for_stored(cg)
                  if is_cell_reachable(robot, cl)]
            if not ac:
                continue
            pick_cell = min(ac,
                            key=lambda cl:
                            abs(robot.cell[0]-cl[0]) + abs(robot.cell[1]-cl[1]))

        if not is_cell_reachable(robot, pick_cell):
            continue

        # DROP-cell
        if cg.id in world.UNLOAD_REQUESTS:
            drop_cell = find_free_unload_zone_cell()
            if drop_cell is None or not is_cell_reachable(robot, drop_cell):
                continue
            reserved_unload_cells.append(drop_cell)
            world.UNLOAD_ZONE_OCCUPIED.add(drop_cell)
            drop_meta = {"kind": "drop_zone"}
        else:
            res = find_nearest_free_shelf_cell(pick_cell)
            if res is None or not is_cell_reachable(robot, res[0]):
                continue
            drop_cell, shelf, lvl, slot = res
            shelf.reserve_spot(cg.id, robot.robot_id)
            drop_meta = {"kind": "drop_shelf",
                         "shelf": shelf, "lvl": lvl, "slot": slot}

        cg.set_reserved()             # резервируем после всех проверок
        cargo_infos.append({"cargo": cg,
                            "pick_cell": pick_cell,
                            "drop_cell": drop_cell,
                            "drop_meta": drop_meta})

    if not cargo_infos:
        for cell in reserved_unload_cells:
            world.UNLOAD_ZONE_OCCUPIED.discard(cell)
        return False

    # ---------- оптимизация порядка PICK-точек ----------
    pick_cells = [inf["pick_cell"] for inf in cargo_infos]
    ordered_picks = RoutePlanner.plan_waypoints([robot.cell] + pick_cells)[1:]

    # ---------- формирование Waypoints ----------
    pick_tasks, drop_tasks = [], []

    used: set[int] = set()
    for pc in ordered_picks:
        # берём ПЕРВЫЙ ещё неиспользованный cargo_info с такой pick-cell
        info_idx = next(
            idx for idx, inf in enumerate(cargo_infos)
            if idx not in used and inf["pick_cell"] == pc
        )
        used.add(info_idx)
        info = cargo_infos[info_idx]
        cg   = info["cargo"]

        # --- PICK ------------------------------------------------------
        if cg.shelf_ref is not None:       # груз на ПОЛКЕ
            pick_tasks.append(Task("pickup_shelf", pc,
                                   cargo_id=cg.id,
                                   shelf=cg.shelf_ref,
                                   shelf_level=cg.shelf_level,
                                   shelf_slot=cg.shelf_slot))
        else:                              # груз на ПОЛУ
            pick_tasks.append(Task("load", pc, cargo_id=cg.id))

        # --- DROP ------------------------------------------------------
        dm = info["drop_meta"]
        if dm["kind"] == "drop_zone":
            drop_tasks.append(Task("unload_zone", info["drop_cell"],
                                   cargo_id=cg.id))
        else:
            drop_tasks.append(Task("unload", info["drop_cell"],
                                   cargo_id=cg.id,
                                   shelf=dm["shelf"],
                                   shelf_level=dm["lvl"],
                                   shelf_slot=dm["slot"]))

    robot.future_waypoints.extend(pick_tasks + drop_tasks)
    if not robot.future_waypoints:
        return False

    robot.assign_task(robot.future_waypoints.pop(0))
    ids = [t.cargo_id for t in pick_tasks]
    logging.info(f"Тик: {SimStats.ticks}. [R{robot.robot_id}] "
                 f"стартовал NN-пакет из {1 + len(robot.future_waypoints)} задач. Picks {ids}.")
    return True

def assign_robot_unload_tasks():
    """
    Назначает задачу «unload» (выгрузка на полку) роботу,
    который ВЕЗЁТ хотя бы один груз и находится в состоянии «Ожидание».
    """
    for rob in world.ROBOTS:
        if rob.future_waypoints:
            continue
        if rob.cargo == 0 or rob.state != "Ожидание":
            continue
        if rob.last_cargo_id in world.UNLOAD_REQUESTS:
            continue
        if (rob.cargo < rob.capacity and
                has_nearby_free_cargo(rob, NEAR_CARGO_DIST)):
            continue

        # собираем всех кандидатов (dist, cell, shelf, level, slot)
        candidates: List[Tuple[int, Cell, Shelf, int, int]] = []
        for cell, (shelf, slot_idx) in world.SHELF_STORE_CELLS.items():
            # перебираем все уровни для этого слот-индекса
            for lvl in range(SHELF_LEVELS):
                if (shelf.occupied[lvl][slot_idx] is None and
                        shelf.reserved[lvl][slot_idx] is None):
                    # доступная ячейка
                    # проверяем, что cell действительно свободна или занята этим же роботом
                    if cell in world.STATIC_OBSTACLES:
                        continue
                    if cell in world.OCCUPIED_NOW and cell != rob.cell:
                        continue
                    dist = abs(rob.cell[0] - cell[0]) + abs(rob.cell[1] - cell[1])
                    candidates.append((dist, cell, shelf, lvl, slot_idx))
                    break  # дальше уровни для этого cell не нужны

        # сортируем по расстоянию
        candidates.sort(key=lambda x: x[0])

        # пытаемся зарезервировать и назначить первую достижимую задачу
        assigned = False
        for _, cell, shelf, lvl, slot_idx in candidates:
            if not is_cell_reachable(rob, cell):
                continue
            # резервируем конкретный slot на конкретном уровне
            shelf.reserved[lvl][slot_idx] = (rob.last_cargo_id, rob.robot_id)
            rob.assign_task(Task(
                "unload",
                goal_cell=cell,
                cargo_id=rob.last_cargo_id,
                shelf=shelf,
                shelf_level=lvl,
                shelf_slot=slot_idx
            ))
            rob.unload_target = (cell, shelf, lvl, slot_idx)
            assigned = True
            break

        # если не нашли ни одного свободного места на полках — отправляем в unload-зону
        if not assigned and rob.task is None:
            cell = (rob.cell if (rob.cell in unload_zone_cells() and
                                 rob.cell not in world.UNLOAD_ZONE_OCCUPIED)
                    else find_free_unload_zone_cell())
            if cell:
                world.UNLOAD_ZONE_OCCUPIED.add(cell)
                rob.assign_task(Task("unload_zone", cell,
                                     cargo_id=rob.last_cargo_id))

def _reachable_free_cargo_exists(rob: "Robot") -> bool:
    """Есть ли вообще достижимый свободный груз для робота (без учёта радиуса)."""
    return any(c.state == "free" and is_cell_reachable(rob, c.cell) for c in world.CARGOS.values())

def assign_unload_zone_tasks():
    """
    Назначает / переназначает задачу 'unload_zone' роботам, в «стопке»
    которых ЕСТЬ ХОТЯ БЫ ОДИН груз из world.UNLOAD_REQUESTS.

    Новое условие: если у робота ещё осталась свободная грузоподъёмность
    И рядом (<= NEAR_CARGO_DIST) есть свободный груз –– даём возможность
    сначала дозагрузиться.  Зона выгрузки получает приоритет только
    когда:
        • робот заполнен ДО предела,  или
        • поблизости свободных грузов нет.
    """
    for rob in world.ROBOTS:

        # ── NEW: не прерываем активный NN-пакет ────────────────────────
        if rob.future_waypoints:
            continue

        # ── нет запрошенных грузов на борту ────────────────────────────
        if not any(cid in world.UNLOAD_REQUESTS for cid in rob.carried):
            continue

        # ── хотим дозагрузиться, если есть место и «свободные» рядом ──
        if (rob.cargo < rob.capacity and
                has_nearby_free_cargo(rob, NEAR_CARGO_DIST)):
            continue  # сначала добираем ближайший груз

        # ── уже едет в unload-zone ─────────────────────────────────────
        if rob.task and rob.task.task_type == "unload_zone":
            continue

        # ── ищем свободную клетку зоны выгрузки ───────────────────────
        if (rob.cell in unload_zone_cells()
                and rob.cell not in world.UNLOAD_ZONE_OCCUPIED):
            cell = rob.cell                       # стоим прямо в зоне
        else:
            cell = find_free_unload_zone_cell()
        if cell is None:                          # зона переполнена
            continue

        # ── переназначаем задачу ───────────────────────────────────────
        world.UNLOAD_ZONE_OCCUPIED.add(cell)
        rob.clear_task()                          # снимет старую и резервы

        chosen = next(cid for cid in rob.carried
                      if cid in world.UNLOAD_REQUESTS)
        rob.unload_zone_cell = cell
        rob.assign_task(Task("unload_zone", cell, cargo_id=chosen))
        
def clean_stale_cargo_reservations():
    """Снимает «зависшие» пометки cargo.state == 'reserved'.

    Груз считается сиротой, если:
        – он помечен 'reserved';
        – ни одна текущая задача (в TASK_MANAGER) не ссылается на него;
        – ни один робот не держит его в `cargo_id`;
        – он не запрошен зоной (world.UNLOAD_REQUESTS).
    Такой груз переводится обратно в состояние 'free'.
    """
    # Учитываем все задачи, которые могут держать резервирование груза:
    #  • load         — резервация свободного груза в зоне погрузки
    #  • pickup_shelf — резервация груза на полке
    reserved_by_tasks = {
        t.cargo_id
        for t in TASK_MANAGER.get_all()
        if t.cargo_id is not None and t.task_type in ("load", "pickup_shelf")
    }

    reserved_by_future = {
        t.cargo_id
        for r in world.ROBOTS
        for t in r.future_waypoints
        if t.cargo_id is not None and t.task_type in ("load", "pickup_shelf")
    }

    reserved_by_robots = {
        r.cargo_id
        for r in world.ROBOTS
        if r.cargo_id is not None
    }
    
    legit = reserved_by_tasks | reserved_by_future | reserved_by_robots

    for cargo in world.CARGOS.values():
        if (cargo.state == "reserved" and cargo.id not in legit):
            # «сирота» – делаем снова stored/free
            if cargo.shelf_ref is None:
                cargo.set_free()
                logging.debug(
                    f"Тик: {SimStats.ticks}. Cargo {cargo.id} → free (reserve cleared)")
            else:
                cargo.state = "stored"
                cargo.obj.color = (CARGO_REQUESTED_COLOR
                                   if cargo.id in world.UNLOAD_REQUESTS
                                   else CARGO_STORED_COLOR)
                logging.debug(
                    f"Тик: {SimStats.ticks}. Cargo {cargo.id} → stored (reserve cleared)")

# ---  СОБИРАЕМ МУСОР В UNLOAD-ZONE  ---
def clean_stale_unload_zone_reservations():
    """
    Снимает пометки world.UNLOAD_ZONE_OCCUPIED, которые больше
    не связаны ни с одним активным Task и ни с одним роботом.
    """
    legit: Set[Cell] = set()

    # 1. клетки под роботами, которые реально выгружаются
    for rob in world.ROBOTS:
        if rob.unload_zone_cell:
            legit.add(rob.unload_zone_cell)

    # 2. клетки, фигурирующие в активных задачах
    for t in TASK_MANAGER.get_all():
        if t.task_type == "unload_zone":
            legit.add(t.goal_cell)

    # 3. убираем всё лишнее
    for cell in list(world.UNLOAD_ZONE_OCCUPIED - legit):
        world.UNLOAD_ZONE_OCCUPIED.discard(cell)
        logging.debug(f"Тик: {SimStats.ticks}. Stale unload-zone reservation freed: {cell}")

# ---  СТОРОЖ ЗАПРОШЕННЫХ ГРУЗОВ  ---
def enforce_unload_request_flags():
    """
    Каждый тик убеждаемся, что все грузы из world.UNLOAD_REQUESTS
    остаются помеченными (for_unload_zone == True) и выделены красным.
    Если ящик уже на роботе – цвет трогать не нужно.
    """
    for cid in list(world.UNLOAD_REQUESTS):
        cargo = world.CARGOS.get(cid)
        if cargo is None:              # ящик уже доставлен и удалён
            world.UNLOAD_REQUESTS.discard(cid)
            continue
        if not cargo.for_unload_zone:
            cargo.for_unload_zone = True
        if cargo.state != "on_robot":
            cargo.obj.color = CARGO_REQUESTED_COLOR

# --- ЗОНА ВЫГРУЗКИ: генерация запросов и обслуживание ---
def try_generate_unload_request():
    """Раз в cfg.unload_request_freq тиков создаёт запрос на случайный груз."""
    if not world.CARGOS:
        return
    candidates = [c for c in world.CARGOS.values()
                  if c.state in ("free", "reserved", "on_robot", "stored")]
    if not candidates:
        return
    cargo = random.choice(candidates)
    if cargo.id in world.UNLOAD_REQUESTS:
        return
    world.UNLOAD_REQUESTS.add(cargo.id)
    cargo.for_unload_zone = True
    cargo.obj.color = CARGO_REQUESTED_COLOR
    logging.info(f"Тик: {SimStats.ticks}. Зона выгрузки запросила груз: {cargo.id}")

def find_free_unload_zone_cell() -> Optional[Cell]:
    """Возвращает первую свободную клетку зоны выгрузки."""
    for cell in unload_zone_cells():
        if (cell in world.UNLOAD_ZONE_OCCUPIED or
            any(r.cell == cell for r in world.ROBOTS)):
            continue
        return cell
    return None

# --- Карта и статичные препятствия ---
def build_static_obstacles():
    """Генерирует статичные препятствия (стены, полки)."""
    world.STATIC_OBSTACLES.clear()
    for i in range(GRID_SIZE):
        world.STATIC_OBSTACLES.update({(i, -1), (i, GRID_SIZE),
                                 (-1, i), (GRID_SIZE, i)})
    for x, z in shelf_positions():
        cell_x = round(x / CELL_SIZE - SHELF_LENGTH / 2)
        cell_z = round(z / CELL_SIZE - SHELF_WIDTH / 2)
        for dx in range(SHELF_LENGTH):
            for dz in range(SHELF_WIDTH):
                world.STATIC_OBSTACLES.add((cell_x + dx, cell_z + dz))

def delete_all_cargos():
    """Полный сброс грузов, резервов полок и задач."""

    # 1. убираем визуальные объекты грузов
    for cargo in world.CARGOS.values():
        cargo.remove()
    world.CARGOS.clear()
    world.CARGO_ID_SEQ = 1
    world.CARGO_GEN_STOPPED = False

    # 2. обнуляем состояние роботов
    for rob in world.ROBOTS:
        rob.cargo = 0
        rob.carried.clear()
        rob.cargo_id = None
        rob.busy_to_tick = 0
        rob.unload_target = None
        rob.unload_ticks_left = 0
        rob.clear_task()

    # 3. сбрасываем полки
    for shelf in world.SHELVES:
        shelf.occupied = [[None]*SHELF_SLOTS for _ in range(SHELF_LEVELS)]
        shelf.reserved = [[None]*SHELF_SLOTS for _ in range(SHELF_LEVELS)]

    # 4. полностью очищаем пул задач и «запросов»
    TASK_MANAGER.clear()
    world.UNLOAD_REQUESTS.clear()
    world.UNLOAD_ZONE_OCCUPIED.clear()

    # --- Сброс статистики симуляции ---
    SimStats.ticks            = 0
    SimStats.cargo_generated  = 0
    SimStats.shelf_current    = 0
    SimStats.shelf_total      = 0
    SimStats.zone_total       = 0
    SimStats.max_route_len    = 0
    SimStats.total_route_len  = 0
    SimStats.route_cnt        = 0
    SimStats.cells_moved      = 0

# --- Генерация грузов ---
def should_stop_cargo_gen() -> bool:
    """Определяет, нужно ли останавливать генерацию грузов (заполнены все ячейки или все полки)."""
    # Проверка свободных ячеек зоны погрузки
    load_cells = load_zone_cells()
    zone_full = all(
        any(cargo.cell == cell and cargo.state != "stored" for cargo in world.CARGOS.values())
        or any(rob.cell == cell for rob in world.ROBOTS)
        for cell in load_cells
    )
    # Проверка заполненности всех полок
    shelves_full = all(all(
        shelf.occupied[level][slot] is not None or shelf.reserved[level][slot] is not None
        for level in range(SHELF_LEVELS) for slot in range(SHELF_SLOTS))
        for shelf in world.SHELVES
    )
    return zone_full or shelves_full

def try_generate_cargo():
    """Пытается сгенерировать новый груз на свободной ячейке зоны погрузки."""
    load_cells = load_zone_cells()
    free_cells = [
        cell for cell in load_cells
        if all(cargo.cell != cell or cargo.state == "stored" for cargo in world.CARGOS.values())
        and not any(rob.cell == cell for rob in world.ROBOTS)
    ]
    if not free_cells:
        return
    cell = free_cells[0]
    cid = world.CARGO_ID_SEQ
    world.CARGO_ID_SEQ += 1
    cargo = Cargo(cid, cell)
    world.CARGOS[cid] = cargo
    SimStats.cargo_generated += 1

def set_load_zone_alert(alert: bool):
    """Меняет цвет зоны погрузки на предупреждающий или обычный."""
    w, d = LOAD_ZONE_SIZE
    for x in range(w):
        for z in range(GRID_SIZE - d, GRID_SIZE):
            pos = vector((x + 0.5) * CELL_SIZE, GRID_Y_OFFSET, (z + 0.5) * CELL_SIZE)
            boxes = [obj for obj in world.MAIN_SCENE.objects
                     if isinstance(obj, box) and obj.pos.equals(pos) and obj.size.y < 0.05]
            for b in boxes:
                b.color = LOAD_ZONE_COLOR_ALERT if alert else LOAD_ZONE_COLOR

# --- Фазы одного тика ---
def _phase_generate():
    """Фаза 0: генерация запросов на выгрузку и новых грузов."""
    if world.UNLOAD_REQ_ENABLED and (world.TICK_COUNTER % cfg.unload_request_freq == 0):
        try_generate_unload_request()
    stop_gen = should_stop_cargo_gen()
    if stop_gen != world.CARGO_GEN_STOPPED:
        set_load_zone_alert(stop_gen)
    world.CARGO_GEN_STOPPED = stop_gen
    if (world.CARGO_GEN_ENABLED
            and (world.TICK_COUNTER % cfg.generation_freq == 0)
            and not world.CARGO_GEN_STOPPED):
        try_generate_cargo()

def _phase_finish_operations():
    """Фаза 1: завершение всех долгих операций у роботов."""
    for r in world.ROBOTS:
        r.try_finish_unload()
        r.try_finish_unload_zone()
        r.try_finish_pickup_shelf()
        r.try_finish_recharge()
        r.try_pickup_cargo()

def _phase_cleanup_and_dispatch():
    """Фаза 2: валидация задач, очистка резервов и раздача новых."""
    TASK_MANAGER.validate_all_tasks()
    clean_stale_cargo_reservations()
    clean_stale_unload_zone_reservations()
    enforce_unload_request_flags()
    _dispatch_all_tasks()

def _phase_movement():
    """Фаза 3: перемещение роботов по предложенным клеткам."""
    # собираем занятые клетки
    world.OCCUPIED_NOW = {r.cell for r in world.ROBOTS}
    world.PROPOSED_CELLS.clear()
    # каждый предлагает следующий шаг
    for r in world.ROBOTS:
        r.propose_next(world.OCCUPIED_NOW)
    # разрешаем движение по приоритету id
    for cell, lst in world.PROPOSED_CELLS.items():
        lst.sort(key=lambda rob: rob.robot_id)
        for idx, rob in enumerate(lst):
            rob.confirm_move(allowed=(idx == 0))
    # обновляем статистику и позиции грузов
    SimStats.ticks += 1
    update_cargos_on_robots()

# --- Динамические препятствия ---
def on_click(evt):
    """Обработчик клика мыши - добавляет или убирает динамическое препятствие."""
    if not hasattr(scene.mouse, "project"):
        return
    pt = scene.mouse.project(normal=vector(0, 1, 0))
    if pt is None:
        return
    cell = (int(pt.x // CELL_SIZE), int(pt.z // CELL_SIZE))
    if not (0 <= cell[0] < GRID_SIZE and 0 <= cell[1] < GRID_SIZE):
        return

    # --- запрет на размещение препятствий ---
    # прямо на Load/Unload-зонах или на парковочных местах
    if cell in load_zone_cells() or cell in unload_zone_cells() or cell in world.PARKING_ZONES:
        return
    # в радиусе 6 (евклидово) от любой ячейки Load/Unload-зон
    for zone_cell in load_zone_cells() + unload_zone_cells():
        dx = cell[0] - zone_cell[0]
        dz = cell[1] - zone_cell[1]
        if dx*dx + dz*dz <= 6*6:
            return

    if cell in world.STATIC_OBSTACLES:
        return
    if cell in world.DYNAMIC_OBSTACLES:
        try:
            world.DYNAMIC_OBSTACLES[cell].visible = False
        except Exception as e:
            logging.error(f"Тик: {SimStats.ticks}. Ошибка удаления препятствия: {e}")
        del world.DYNAMIC_OBSTACLES[cell]
    else:
        # не добавляем поверх робота
        if any(r.cell == cell for r in world.ROBOTS):
            return
        world.DYNAMIC_OBSTACLES[cell] = _make_box(
            cell_to_world(cell),
            vector(CELL_SIZE, CELL_SIZE, CELL_SIZE),
            vector(0.1, 0, 0.2)
        )

# --- Обработка тика ---
def _dispatch_all_tasks() -> None:
    """
    Многопроходовой диспетчер: в каждом цикле пытаемся назначить
    **все** возможные задачи, строго сохраняя приоритеты 
        1. recharge (зарядка)
        2. unload_zone (если груз уже везут или запрошен зоной выгрузки)
        3. unload   (хранение перевозимого груза)
        4. load     (запрошенные зоной выгрузки грузы)
        5. load     (обычные грузы на хранение)

    Цикл повторяется, пока за проход находится хотя бы одна новая задача.
    Таким образом, к концу работы функции каждый робот либо занят,
    либо действительно нет ни одной доступной задачи.
    """
    while True:
        # --- NN+2-opt: пробуем сформировать пакеты Pick/Drop до раздачи обычных задач --
        for rob in world.ROBOTS:
            collect_candidate_waypoints(rob)

        assigned_before = sum(1 for r in world.ROBOTS if r.task)

        # --- роботы с NN-пакетом обрабатываются отдельно ---
        busy_with_nn = {r for r in world.ROBOTS if r.future_waypoints}

        # --- приоритет 0: зарядка ---
        assign_recharge_tasks()
        
        # --- приоритет 1: погрузка со стеллажей ---
        assign_pickup_shelf_tasks()

        # --- приоритет 2: unload-zone (для запрошенных грузов) ---
        assign_unload_zone_tasks()

        # --- приоритет 3: выгрузка на полку ---
        assign_robot_unload_tasks()

        # --- приоритет 4: обычная погрузка ---
        assign_robot_load_tasks()

        # --- пропуск назначения, если у робота ещё есть Waypoints ----
        for rob in busy_with_nn:
            # отбрасываем все ведущие Pick, если робот уже переполнен
            while (rob.future_waypoints and
                   rob.cargo >= rob.capacity and
                   rob.future_waypoints[0].task_type in ("load", "pickup_shelf")):
                rob.future_waypoints.pop(0)

            if rob.task is not None or not rob.future_waypoints:
                continue  # либо занят, либо задач не осталось

            rob.assign_task(rob.future_waypoints.pop(0))
            
        # --- детектор «зависших» роботов ---
        for rob in world.ROBOTS:
            if (rob.state == "Ожидание" and
                rob.cargo > 0 and
                rob.task is None and
                not rob.future_waypoints):
                logging.warning(
                    f"Тик: {SimStats.ticks}. [R{rob.robot_id}] Робот c {rob.cargo} груз(ами) остался без задач.")

        assigned_after = sum(1 for r in world.ROBOTS if r.task)
        if assigned_after == assigned_before:
            # ни одной новой задачи — выходим из цикла
            break
        # иначе сделан хотя бы один шаг назначения – повторяем проход
            
def update_world():
    """
    Логика одного тика, разделённая на четыре понятные фазы:
      0) генерация запросов и грузов,
      1) завершение операций,
      2) очистка резервов и раздача задач,
      3) перемещение роботов.
    """
    # Фаза 0: генерация
    _phase_generate()

    # Фаза 1: завершение текущих операций
    _phase_finish_operations()

    # Фаза 2: валидация и раздача новых задач
    _phase_cleanup_and_dispatch()

    # Фаза 3: движение
    _phase_movement()

# --- Метки сторон света ---
def create_direction_labels():
    """Создаёт подписи сторон света вокруг поля."""
    for obj in world.DIRECTION_LABEL_OBJS:
        obj.visible = False
    world.DIRECTION_LABEL_OBJS = []
    for text, x, z, align in DIRECTIONS_LABELS:
        world.DIRECTION_LABEL_OBJS.append(
            _make_label(
                vector(x, GRID_Y_OFFSET + 0.03, z),
                text, color.white, DIRECTION_LABEL_HEIGHT, False, 0.85, align
            )
        )

# --- Получение ячеек для загрузки/выгрузки ---
def load_zone_cells() -> List[Cell]:
    """Ячейки зоны погрузки."""
    w, d = LOAD_ZONE_SIZE
    base_z = GRID_SIZE - d
    return [(dx, base_z + dz) for dz in range(d) for dx in range(w)]

def unload_zone_cells() -> List[Cell]:
    """Ячейки зоны выгрузки."""
    w, d = LOAD_ZONE_SIZE
    base_x = GRID_SIZE - w
    return [(base_x + dx, dz) for dz in range(d) for dx in range(w)]

def assign_cycle_targets():
    """Для циклических патрулей (не используется в базовой логике, только для расширения)."""
    lz = load_zone_cells()
    uz = unload_zone_cells()
    for idx, r in enumerate(world.ROBOTS):
        cycle = [world.PARKING_ZONES[idx % len(world.PARKING_ZONES)],
                 lz[idx % len(lz)],
                 uz[idx % len(uz)]]
        r.cycle_targets = cycle
        if r.cell == cycle[0]:
            r.cycle_idx = 0
            r.assign_path(cycle[1])
        elif r.cell == cycle[1]:
            r.cycle_idx = 1
            r.assign_path(cycle[2])
        elif r.cell == cycle[2]:
            r.cycle_idx = 2
            r.assign_path(cycle[0])
        else:
            r.cycle_idx = 0
            r.assign_path(cycle[0])

# --- 3D-генерация ---

def setup_scene():
    """Устанавливает параметры сцены, регистрирует обработчики."""
    scene.background = color.gray(0.2)
    scene.width  = SCENE_WIDTH
    scene.height = SCENE_HEIGHT
    scene.align  = 'left'
    scene.title  = "3D Simulation Warehouse"
    scene.autoscale = False
    scene.bind("keydown", _on_keydown)
    scene.bind("click", on_click)

    # --- Устанавливаем начальный ракурс камеры ---
    # 1. центрируем «центр внимания» на ячейке (25,25)
    cx = (25 + 0.5) * CELL_SIZE
    cz = (25 + 0.5) * CELL_SIZE
    scene.center = vector(cx, 0, cz)

    # 2. ставим позицию камеры: поднимаемся на 15 ячеек по Y
    scene.camera.pos = scene.center + vector(0, 15 * CELL_SIZE, 20 * CELL_SIZE)

def _on_keydown(evt):
    """Двигает камеру по сцене клавишами WASDQE."""
    key = evt.key.lower()
    step = CELL_SIZE
    fwd = scene.forward.norm()
    right = fwd.cross(scene.up).norm()
    offs = None
    if key in "wasd":
        offs = {"w": fwd, "s": -fwd, "a": -right, "d": right}[key] * step
    elif key in "qe":
        offs = vector(0, step if key == "q" else -step, 0)
    if offs:
        scene.center += offs
        scene.camera.pos += offs

def create_grid_floor():
    """Рисует сетку склада."""
    full = GRID_SIZE * CELL_SIZE
    world.FLOOR_PLANE = _make_box(
        vector(full / 2, GRID_Y_OFFSET, full / 2),
        vector(full, 0.001, full),
        color.gray(0.7), FLOOR_PLANE_OPACITY_BASE
    )
    for i in range(GRID_SIZE + 1):
        curve(canvas=world.MAIN_SCENE,
              pos=[vector(0, GRID_Y_OFFSET, i * CELL_SIZE),
                   vector(full, GRID_Y_OFFSET, i * CELL_SIZE)],
              radius=GRID_LINE_THICKNESS)
        curve(canvas=world.MAIN_SCENE,
              pos=[vector(i * CELL_SIZE, GRID_Y_OFFSET, 0),
                   vector(i * CELL_SIZE, GRID_Y_OFFSET, full)],
              radius=GRID_LINE_THICKNESS)

def shelf_positions():
    """Генерирует позиции всех полок на складе."""
    depth = LOAD_ZONE_SIZE[1]
    z_min = depth + MIN_AISLE_WIDTH
    z_max = GRID_SIZE - depth - MIN_AISLE_WIDTH
    step_z = SHELF_WIDTH + MIN_AISLE_WIDTH
    rows = int((z_max - z_min + SHELF_WIDTH) // step_z)
    for row in range(rows):
        if row in (0, rows - 1) or (row + 1) % CROSS_AISLE_INTERVAL == 0:
            continue
        z = (z_min + row * step_z + SHELF_WIDTH / 2) * CELL_SIZE
        step_x = SHELF_LENGTH + MIN_AISLE_WIDTH
        cols = int((GRID_SIZE - SHELF_LENGTH) // step_x) + 1
        for col in range(cols):
            if col and (col + 1) % PERPENDICULAR_AISLE_INTERVAL == 0:
                continue
            x = (SHELF_LENGTH / 2 + col * step_x) * CELL_SIZE
            yield x, z

def create_shelves():
    """Рисует стеллажи в 3D."""
    for x, z in shelf_positions():
        parts = []
        for lvl, clr in enumerate(SHELF_LEVEL_COLORS):
            y = GRID_Y_OFFSET + (lvl + 0.5) * CELL_SIZE
            parts.append(_make_box(
                vector(x, y, z),
                vector(SHELF_LENGTH * CELL_SIZE, CELL_SIZE, SHELF_WIDTH * CELL_SIZE),
                clr, SHELF_OPACITY
            ))
        compound(parts, canvas=world.MAIN_SCENE)

def create_shelf_models():
    """Создаёт Shelf-объекты и словарь позиций для выгрузки/погрузки."""
    world.SHELVES.clear()
    world.SHELF_STORE_CELLS.clear()
    for x, z in shelf_positions():
        base_cell_x = round(x / CELL_SIZE - SHELF_LENGTH / 2)
        base_cell_z = round(z / CELL_SIZE - SHELF_WIDTH / 2)
        shelf = Shelf(base_cell_x, base_cell_z)
        world.SHELVES.append(shelf)
        for slot in range(SHELF_SLOTS):
            store_cell_front = (base_cell_x + slot, base_cell_z - 1)
            world.SHELF_STORE_CELLS[store_cell_front] = (shelf, slot)
            store_cell_back = (base_cell_x + slot, base_cell_z + SHELF_WIDTH)
            world.SHELF_STORE_CELLS[store_cell_back] = (shelf, slot)

def find_nearest_free_shelf_cell(from_cell: Cell) -> Optional[Tuple[Cell, Shelf, int, int]]:
    """
    Ищет ближайший свободный слот полки.

    Теперь допускает access-ячейку, на которой уже стоит сам робот
    (cell == from_cell).  Это снимает «висение» у стеллажа, когда
    робот заполнен и ждёт задачу выгрузки.
    """
    best_dist = 1_000_000
    best: Optional[Tuple[Cell, Shelf, int, int]] = None

    for cell, (shelf, _) in world.SHELF_STORE_CELLS.items():
        spot = shelf.find_free_spot()
        if spot is None:
            continue                      # полка заполнена
        level, slot_idx = spot

        # access-ячейка занята ЧУЖИМ роботом или статикой – пропускаем
        if cell in world.STATIC_OBSTACLES:
            continue
        if cell in world.OCCUPIED_NOW and cell != from_cell:
            continue

        dist = abs(from_cell[0] - cell[0]) + abs(from_cell[1] - cell[1])
        if dist < best_dist:
            best_dist = dist
            best = (cell, shelf, level, slot_idx)

    return best

def access_cells_for_stored(cargo: "Cargo") -> List[Cell]:
    """Возвращает список ячеек перед/за нужным слотом полки, где лежит cargo."""
    if not cargo.shelf_ref:
        return []
    cells: List[Cell] = []
    sh = cargo.shelf_ref
    target_slot = cargo.shelf_slot
    for cell, (shelf, slot) in world.SHELF_STORE_CELLS.items():
        if shelf is sh and slot == target_slot:
            cells.append(cell)
    return cells

def delete_parking_zones():
    """Удаляет все зоны парковки с поля."""
    for obj in world.PARKING_OBJS:
        obj.visible = False
    world.PARKING_OBJS.clear()
    world.PARKING_ZONES.clear()

def create_parking_zones(count: int):
    """Создаёт парковочные зоны для всех роботов."""
    delete_parking_zones()
    for idx in range(count):
        row, col = divmod(idx, 10)
        cell = (col * (1 + PARKING_CELL_OFFSET), row * PARKING_ROW_SPACING)
        world.PARKING_ZONES.append(cell)
        px, pz = cell
        world.PARKING_OBJS.append(
            _make_box(
                cell_to_world(cell), 
                vector(CELL_SIZE, PARKING_BOX_HEIGHT, CELL_SIZE),
                color.white, 0.4
            )
        )
        world.PARKING_OBJS.append(
            _make_label(
                vector((px + 0.5) * CELL_SIZE, PARKING_LABEL_HEIGHT, (pz + 0.5) * CELL_SIZE),
                str(idx + 1)
            )
        )

def create_load_unload_zones():
    """Рисует зоны погрузки и выгрузки."""
    w, d = LOAD_ZONE_SIZE
    full = GRID_SIZE * CELL_SIZE
    for x in range(w):
        for z in range(GRID_SIZE - d, GRID_SIZE):
            _make_box(
                vector((x + 0.5) * CELL_SIZE, GRID_Y_OFFSET, (z + 0.5) * CELL_SIZE),
                vector(CELL_SIZE, LOAD_ZONE_BOX_HEIGHT, CELL_SIZE),
                LOAD_ZONE_COLOR, 0.5
            )
    _make_label(
        vector((w / 2) * CELL_SIZE, 0.35, full - d * CELL_SIZE + 0.5 * CELL_SIZE),
        "Load Zone", color.white, LOAD_ZONE_LABEL_HEIGHT
    )
    for x in range(GRID_SIZE - w, GRID_SIZE):
        for z in range(d):
            _make_box(
                vector((x + 0.5) * CELL_SIZE, GRID_Y_OFFSET, (z + 0.5) * CELL_SIZE),
                vector(CELL_SIZE, LOAD_ZONE_BOX_HEIGHT, CELL_SIZE),
                UNLOAD_ZONE_COLOR, 0.5
            )
    _make_label(
        vector(full - w * CELL_SIZE / 2, 0.35, 0.5 * CELL_SIZE),
        "Unload Zone", color.white, UNLOAD_ZONE_LABEL_HEIGHT
    )

# --- Роботы ---
def delete_robots():
    """Удаляет всех роботов со сцены."""
    for r in world.ROBOTS:
        r.remove()
    world.ROBOTS.clear()

def create_robots(count: int):
    """Создаёт всех роботов в начальных точках."""
    delete_robots()
    for i in range(count):
        world.ROBOTS.append(Robot(i + 1, world.PARKING_ZONES[i]))

# --- GUI ---
class GUI:
    """Пользовательский интерфейс."""
    def __init__(self, config: 'SimConfig', state: 'SimulationState'):
        self.cfg   = config
        self.state = state
        self.main_scene = world.MAIN_SCENE

        # 1. левый столбец: настройки под 3-D-сценой
        self._build_settings_panel()

        # 2. правый столбец – единый canvas для статистики + таблицы
        self._build_table_panel()
        self._build_stats_panel()

        # 3. строки таблицы роботов
        self._table_rows: List[Dict] = []
        self._init_table_rows()

        self.main_scene.select()

    def _build_settings_panel(self) -> None:
        scene.append_to_caption("--- Параметры симуляции ---\n\n")
        scene.append_to_caption("Алгоритм построения маршрутов: ")
        self.algorithm_menu = menu(
            choices=["Primitive", "NN+2-opt"],
            index=0, bind=self._on_algorithm_change
        )
        scene.append_to_caption("\n\n")

        # --- тик ---
        self.tick_slider, self.tick_input = self._create_slider(
            "Длительность тика, сек: ",
            TICK_MIN, TICK_MAX, 0.01,
            self.cfg.tick_duration,
            self._on_tick_change, "{:.2f}"
        )

        # --- генерация грузов ---
        self.gen_slider, self.gen_input = self._create_slider(
            "Частота генерации, тиков: ",
            GEN_MIN, GEN_MAX, 1,
            self.cfg.generation_freq,
            self._on_gen_change, "{}", add_newline=False
        )
        self.gen_toggle_btn = button(text="остановить", bind=self._on_gen_toggle)
        scene.append_to_caption("\n")

        # --- запросы выгрузки ---
        self.req_slider, self.req_input = self._create_slider(
            "Частота запроса выгрузки, тиков: ",
            1, 40, 1,
            self.cfg.unload_request_freq,
            self._on_req_change, "{}", add_newline=False
        )
        self.req_toggle_btn = button(text="остановить", bind=self._on_req_toggle)
        scene.append_to_caption("\n")
        
        # --- грузоподъёмность ---
        self.cap_slider, self.cap_input = self._create_slider(
            "Грузоподъёмность робота: ",
            1, MAX_ROBOT_CAPACITY, 1,
            self.cfg.capacity,
            self._on_cap_change, "{}",
        )

        # --- количество роботов ---
        self.count_slider, self.count_input = self._create_slider(
            "Количество роботов: ",
            COUNT_MIN, COUNT_MAX, 1,
            self.cfg.robot_count,
            self._on_count_change, "{}"
        )

        # --- кнопки управления ---
        scene.append_to_caption("\n")
        self.start_btn = button(text="Запуск", bind=self._on_start)
        button(text="  ", bind=lambda _: None, disabled=True)
        self.pause_btn = button(text="Пауза", bind=self._on_pause, disabled=True)
        button(text="  ", bind=lambda _: None, disabled=True)
        self.regen_btn = button(text="Перегенерация", bind=self._on_regen)
        button(text="  ", bind=lambda _: None, disabled=True)
        button(text="Выход", bind=lambda _: self.state.stop())

    def _write_table_header(self):
        self.table_canvas.append_to_caption(
            " ID |         Состояние         | Направ.|     ID грузов     |      Задача      |\n"
        )
        self.table_canvas.append_to_caption(
            "----+-------------------------+---------+------------------+-----------------+\n"
        )

    def _build_stats_panel(self):
        tc = self.table_canvas
        tc.append_to_caption("\n--- Статистика (online) ---\n\n")
        self.stat_fields = {}
        for key, label in (
            ("ticks",          "Тики: "),
            ("generated",      "Сгенерировано грузов: "),
            ("shelf_now",      "На полках сейчас: "),
            ("shelf_total",    "Выгружено на полки: "),
            ("zone_total",     "Доставлено в зону: "),
            ("longest_route",  "Длина макс. маршрута: ")
        ):
            tc.append_to_caption(label)
            self.stat_fields[key] = wtext(canvas=tc, text="0")
            tc.append_to_caption("\n")

        # ── пустая строка и шапка таблицы роботов ──
        tc.append_to_caption("\n--- Состояния роботов ---\n\n")
        self._write_table_header()

    def _build_table_panel(self) -> None:
        self.table_canvas = canvas(
            width=TABLE_WIDTH, height=0,
            align='right', background=color.gray(0.15)
        )

    def _create_slider(self, label_text: str, vmin: float, vmax: float,
                       step: float, default: float, cb, fmt: str,
                       add_newline: bool = True):
        scene.append_to_caption(label_text)
        sld = slider(min=vmin, max=vmax, step=step, value=default,
                     bind=cb, length=200)
        inp = winput(text=fmt.format(default), width=60,
                     bind=partial(self._on_input_edit, sld, vmin, vmax,
                                  step, cb, fmt))
        if add_newline:
            scene.append_to_caption("\n")
        return sld, inp

    def _init_table_rows(self):
        for idx in range(ROBOTS_COUNT_MAX):
            self._table_rows.append(self._create_table_row(idx))
        self.refresh_table()

    def _create_table_row(self, idx: int) -> Dict:
        """Создаёт строку таблицы фиксированной ширины."""
        id_field        = winput(text=f"{idx + 1}", width=30,  disabled=True, bind=lambda _: None)
        state_field     = winput(text="",           width=180, disabled=True, bind=lambda _: None)
        direction_field = winput(text="",           width=70,  disabled=True, bind=lambda _: None)
        cargo_field     = winput(text="",           width=125,  disabled=True, bind=lambda _: None)
        task_field      = winput(text="",           width=125,  disabled=True, bind=lambda _: None)
        discharge_btn   = button(text="Разряжен",
                                 bind=partial(self._on_discharge_click, idx))
        self.table_canvas.append_to_caption("\n")
        return {
            "id": id_field,
            "state": state_field,
            "direction": direction_field,
            "cargo": cargo_field,
            "task": task_field,
            "discharge_btn": discharge_btn
        }
        
    def _on_gen_toggle(self, _):
        world.CARGO_GEN_ENABLED = not world.CARGO_GEN_ENABLED
        self.gen_toggle_btn.text = "остановить" if world.CARGO_GEN_ENABLED else "возобновить"

    def _on_req_toggle(self, _):
        world.UNLOAD_REQ_ENABLED = not world.UNLOAD_REQ_ENABLED
        self.req_toggle_btn.text = "остановить" if world.UNLOAD_REQ_ENABLED else "возобновить"
        
    def _on_cap_change(self, sld: slider):
        """Изменяет cfg.capacity и сразу обновляет ВСЕ существующие роботы."""
        new_val = int(round(sld.value))
        self.cfg.capacity = new_val
        self.cap_input.text = str(new_val)

        # --- применяем к уже созданным роботам ---
        for rob in world.ROBOTS:
            rob.capacity = new_val

        # робот мог стать переполненным ─ сообщим в лог
        for rob in world.ROBOTS:
            if rob.cargo > rob.capacity:
                logging.warning(f"Тик: {SimStats.ticks}. [R{rob.robot_id}] перегружен "
                                f"({rob.cargo}>{rob.capacity}) после изменения capacity")

    def _on_input_edit(self, sld: slider, vmin: float, vmax: float,
                       step: float, cb, fmt: str, inp: winput):
        try:
            val = float(inp.text.replace(",", "."))
        except ValueError:
            logging.warning("Неверный формат числа")
            inp.text = fmt.format(sld.value)
            return
        if val < vmin or val > vmax:
            logging.warning("Значение вне допустимого диапазона")
        val = max(vmin, min(vmax, val))
        val = round(val / step) * step
        sld.value = val
        cb(sld)
        inp.text = fmt.format(val)

    def _on_tick_change(self, sld: slider):
        self.cfg.tick_duration = sld.value
        self.tick_input.text = "{:.2f}".format(sld.value)
        self.state.tick_duration = sld.value

    def _on_gen_change(self, sld: slider):
        self.cfg.generation_freq = int(round(sld.value))
        self.gen_input.text = str(self.cfg.generation_freq)
        
    def _on_req_change(self, sld: slider):
        self.cfg.unload_request_freq = int(round(sld.value))
        self.req_input.text = str(self.cfg.unload_request_freq)

    def _on_count_change(self, sld: slider):
        new_val = int(round(sld.value))
        self.cfg.robot_count = new_val
        self.count_input.text = str(new_val)
        if not self.state.running:
            self._apply_robot_count()

    def _on_algorithm_change(self, m: menu):
        if not self.state.running:
            self.cfg.algorithm = m.selected

    def _on_start(self, _):
        if self.state.running:
            return
        self.state.start()
        self.start_btn.disabled = True
        self.pause_btn.disabled = False
        self.algorithm_menu.disabled = True
        self.count_slider.disabled = True
        self.count_input.disabled = True
        self.cap_slider.disabled = True
        self.cap_input.disabled = True
        self.refresh_table()

    def _on_pause(self, _):
        if not self.state.running:
            return
        self.state.toggle_pause()
        self.pause_btn.text = "Продолжить" if self.state.paused else "Пауза"

    def _on_regen(self, _):
        self.state.running = False
        self.state.paused = False
        self.start_btn.disabled = False
        self.pause_btn.disabled = True
        self.pause_btn.text = "Пауза"
        self.algorithm_menu.disabled = False
        self.count_slider.disabled = False
        self.cap_slider.disabled = False
        self.cap_input.disabled = False
        self.count_input.disabled = False

        delete_robots()
        delete_parking_zones()
        delete_all_cargos()
        # Сброс значений в окошках статистики
        for field in self.stat_fields.values():
            field.text = "0"
        create_parking_zones(self.cfg.robot_count)
        create_robots(self.cfg.robot_count)

        # Возвращаем зоне погрузки исходный (зелёный) цвет
        set_load_zone_alert(False)

        self.refresh_table()

    def _on_discharge_click(self, idx: int, _):
        """Помечаем робота на подзарядку (с учётом текущей загрузки)."""
        if idx >= len(world.ROBOTS):
            return
        rob = world.ROBOTS[idx]

        # уже стоит в очереди на зарядку – ничего не делаем
        if rob.want_recharge or rob.state == "Зарядка":
            return

        rob.want_recharge = True
        logging.info(f"Тик: {SimStats.ticks}. Robot {rob.robot_id} flagged for recharge")

        # если не везёт груз, снимаем лишние задачи немедленно
        if rob.cargo == 0 and rob.task and rob.task.task_type not in ("recharge",
                                                                      "unload",
                                                                      "unload_zone"):
            rob.clear_task()

        self.refresh_table()

    def refresh_stats(self):
        self.stat_fields["ticks"].text         = str(SimStats.ticks)
        self.stat_fields["generated"].text     = str(SimStats.cargo_generated)
        self.stat_fields["shelf_now"].text     = str(SimStats.shelf_current)
        self.stat_fields["shelf_total"].text   = str(SimStats.shelf_total)
        self.stat_fields["zone_total"].text    = str(SimStats.zone_total)
        self.stat_fields["longest_route"].text = str(SimStats.max_route_len)

    def refresh_table(self):
        """Обновляет все строки таблицы роботов."""
        for i, row in enumerate(self._table_rows):
            if i < self.cfg.robot_count:
                rob = world.ROBOTS[i]
                row["id"].text = str(rob.robot_id)

                # --- состояние + обратный отсчёт ---
                state_text = rob.state
                timed = ("Выгрузка", "Погрузка",
                         "Погрузка со стеллажа", "Выгрузка в зоне",
                         "Зарядка")
                if rob.state in timed and getattr(rob, "busy_to_tick", 0) > world.TICK_COUNTER:
                    left = rob.busy_to_tick - world.TICK_COUNTER
                    state_text += f" ({left})"
                row["state"].text = state_text

                # --- направление ---
                dirn = rob.get_next_direction()
                row["direction"].text = dirn if dirn else ""

                # --- груз ---
                ids = ",".join(map(str, rob.carried))
                row["cargo"].text = (ids if len(ids) <= 12 else ids[:11] + "…") or "-"

                # --- текущая задача ---
                row["task"].text = rob.task.task_type if rob.task else "-"

                row["discharge_btn"].disabled = False
            else:
                for key in ("id", "state", "direction", "cargo", "task"):
                    row[key].text = ""
                row["discharge_btn"].disabled = True

    def _apply_robot_count(self):
        """Полное пересоздание паркинга и роботов после изменения количества."""
        delete_robots()
        delete_parking_zones()
        create_parking_zones(self.cfg.robot_count)
        create_robots(self.cfg.robot_count)
        self.refresh_table()

@dataclass
class SimConfig:
    algorithm: str = "Primitive"
    tick_duration: float = 0.1
    generation_freq: int = 5
    unload_request_freq: int = 10
    capacity: int = 5
    robot_count: int = 10

class SimulationState:
    def __init__(self, tick_duration: float):
        self.running = False
        self.paused = False
        self.exit_flag = False
        self.tick_duration = tick_duration

    def start(self):
        self.running, self.paused = True, False
        logging.info("Simulation started")

    def toggle_pause(self):
        self.paused = not self.paused
        logging.info("Simulation paused" if self.paused else "Simulation resumed")

    def stop(self):
        self.exit_flag = True

    def should_exit(self) -> bool:
        return self.exit_flag

    def is_active(self) -> bool:
        return self.running and not self.paused
        
def show_instruction_modal():
    """Показывает окно с инструкцией по управлению (HTML/JS, поверх всех элементов вкладки)."""
    html = '''
    <div id="sim-instruction-modal" style="
        position: fixed; top: 0; left: 0; width: 100vw; height: 100vh;
        background: rgba(30,30,30,0.85); z-index: 9999;
        display: flex; align-items: center; justify-content: center;
    ">
      <div style="
        background: #23272b; color: #fff; border-radius: 10px; padding: 32px 36px;
        max-width: 1000px; box-shadow: 0 4px 32px #0009; font-size: 18px; position: relative;
        border: 1.5px solid #444;
      ">
        <button onclick="document.getElementById('sim-instruction-modal').remove()" style="
            position: absolute; right: 16px; top: 12px; background: none; border: none; color: #bbb;
            font-size: 28px; cursor: pointer; line-height: 1;
        " title="Закрыть">&times;</button>
        <h2 style="margin: 0 0 12px 0; font-size: 24px; font-weight: 700;">Управление симуляцией</h2>
        <u3 style="margin: 0 0 10px 10px; font-size: 14 px;">Возможно понадобится понизить масштаб страницы ниже <b>80%</b> для корректного отображения.</u3>
        <u3 style="margin: 0 0 10px 10px; font-size: 14 px;">Убедитесь, что все элементы интерфейса расположены полностью на экране.</u3>
        <ul style="margin: 0 0 10px 24px; padding: 0; line-height: 1.6;">
          <li><b>Камера:</b> вращение &mdash; <b>ПКМ</b> и мышь; зум &mdash; колесо; панорамирование &mdash; <b>Shift</b>+<b>ЛКМ</b></li>
          <li><b>Клавиши:</b> <b>WASD</b> &mdash; перемещение камеры, <b>Q/E</b> &mdash; вверх/вниз</li>
          <li><b>Добавить/убрать препятствие:</b> клик ЛКМ по свободной ячейке</li>
        </ul>
        <div style="font-size: 14px; color: #aaa; margin-top: 6px;">
          Это окно можно закрыть.
        </div>
      </div>
    </div>
    '''
    scene.append_to_caption(html)

# --- MAIN ---
def main():
    global cfg
    cfg = SimConfig()
    state = SimulationState(cfg.tick_duration)
    show_instruction_modal()
    setup_scene()
    world.MAIN_SCENE = scene
    create_grid_floor()
    create_shelves()
    create_shelf_models()
    create_parking_zones(cfg.robot_count)
    create_load_unload_zones()
    build_static_obstacles()
    create_robots(cfg.robot_count)
    create_direction_labels()
    ui = GUI(cfg, state)
    while not state.should_exit() and world.TICK_COUNTER < 5000:
        rate(1 / max(state.tick_duration, 1e-3))
        if state.is_active():
            world.TICK_COUNTER += 1
            world.FLOOR_PLANE.opacity = FLOOR_PLANE_OPACITY_BASE + FLOOR_PLANE_OPACITY_DELTA * math.sin(world.TICK_COUNTER * 0.1)
            update_world()
            ui.refresh_table()
            ui.refresh_stats()
    delete_robots()
    delete_parking_zones()
    print("\n============  С Т А Т И С Т И К А  ============")
    print(f"Тиков:                                  {SimStats.ticks}")
    print(f"Сгенерировано грузов:                   {SimStats.cargo_generated}")
    print(f"Выгружено на полки (всего):             {SimStats.shelf_total}")
    print(f"Лежит на полках (на последний момент):  {SimStats.shelf_current}")
    print(f"Доставлено в зону выгрузки (всего):     {SimStats.zone_total}")
    print(f"Самый длинный маршрут, ячеек:           {SimStats.max_route_len}")
    print(f"Средняя длина маршрута, ячеек:          {SimStats.avg_route_len():.2f}")
    print(f"Пройдено ячеек всеми роботами:          {SimStats.cells_moved}")
    print("===============================================\n")
    delete_all_cargos()
    sys.exit(0)

if __name__ == "__main__":
    main() 
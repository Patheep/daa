"""
Solve a 6 x 6 Assignment Problem using Branch and Bound.

Scenario:
    A teacher must assign 6 students to 6 unique projects.
    Each cost is a student's preference ranking for a project:
        1 = most preferred project
        6 = least preferred project

Goal:
    Minimize the total preference cost while assigning each student exactly
    one project and each project exactly once.
"""

from dataclasses import dataclass, field
import heapq
from math import inf
from typing import List, Tuple


CostMatrix = List[List[int]]


@dataclass(order=True)
class Node:
    """
    Represents one state in the Branch and Bound state-space tree.

    The heap uses 'bound' first because this dataclass is orderable.
    Nodes with a smaller expected total cost are explored earlier.
    """

    bound: int
    current_student: int = field(compare=False)
    assigned_projects: Tuple[int, ...] = field(compare=False)
    cost_so_far: int = field(compare=False)
    estimated_remaining_cost: int = field(compare=False)


def print_matrix(cost_matrix: CostMatrix) -> None:
    """Print the preference matrix in a readable table format."""
    number_of_projects = len(cost_matrix[0])

    print("Preference Cost Matrix")
    print("-" * 50)
    header = "Student \\ Project | " + " ".join(
        f"{'P' + str(project + 1):>3}" for project in range(number_of_projects)
    )
    print(header)
    print("-" * len(header))

    for student_index, row in enumerate(cost_matrix):
        row_values = " ".join(f"{cost:>3}" for cost in row)
        print(f"Student {student_index + 1:>2}      | {row_values}")

    print("-" * 50)
    print()


def calculate_lower_bound(
    cost_matrix: CostMatrix,
    next_student: int,
    assigned_projects: Tuple[int, ...],
) -> int:
    """
    Estimate the minimum additional cost needed to complete the assignment.

    For every unassigned student, we choose the cheapest project that is still
    available. This may underestimate the true final cost because two future
    students might both "want" the same cheapest project. That is fine: a lower
    bound must be optimistic, never too high.

    Branch and Bound uses this estimate to prune:
        if cost_so_far + lower_bound >= best_solution_cost,
        then this node cannot lead to a better solution and can be skipped.
    """
    number_of_students = len(cost_matrix)
    number_of_projects = len(cost_matrix[0])
    assigned_set = set(assigned_projects)

    lower_bound = 0

    for student in range(next_student, number_of_students):
        cheapest_available_cost = inf

        for project in range(number_of_projects):
            if project not in assigned_set:
                cheapest_available_cost = min(
                    cheapest_available_cost,
                    cost_matrix[student][project],
                )

        # This would mean there is no project left for a remaining student.
        # It should not occur in a valid square assignment problem, but it
        # keeps the function safe and general.
        if cheapest_available_cost == inf:
            return inf

        lower_bound += cheapest_available_cost

    return lower_bound


def solve_assignment_branch_and_bound(cost_matrix: CostMatrix) -> Tuple[Tuple[int, ...], int]:
    """
    Find the minimum-cost assignment using Branch and Bound.

    Returns:
        best_assignment:
            A tuple where best_assignment[i] is the project index assigned
            to student i.
        best_cost:
            The minimum total preference cost.
    """
    number_of_students = len(cost_matrix)
    number_of_projects = len(cost_matrix[0])

    if number_of_students != number_of_projects:
        raise ValueError("This implementation expects a square cost matrix.")

    initial_assigned_projects: Tuple[int, ...] = ()
    initial_remaining_cost = calculate_lower_bound(
        cost_matrix,
        next_student=0,
        assigned_projects=initial_assigned_projects,
    )

    root = Node(
        bound=initial_remaining_cost,
        current_student=0,
        assigned_projects=initial_assigned_projects,
        cost_so_far=0,
        estimated_remaining_cost=initial_remaining_cost,
    )

    priority_queue = [root]
    best_cost = inf
    best_assignment: Tuple[int, ...] = ()

    while priority_queue:
        current_node = heapq.heappop(priority_queue)

        # If even this node's optimistic estimate is not better than the best
        # complete solution already found, none of its children can improve it.
        if current_node.bound >= best_cost:
            continue

        student = current_node.current_student

        # A complete assignment assigns all students. Its bound equals its real
        # accumulated cost because no students remain.
        if student == number_of_students:
            if current_node.cost_so_far < best_cost:
                best_cost = current_node.cost_so_far
                best_assignment = current_node.assigned_projects
            continue

        used_projects = set(current_node.assigned_projects)

        for project in range(number_of_projects):
            if project in used_projects:
                continue

            new_assigned_projects = current_node.assigned_projects + (project,)
            new_cost_so_far = current_node.cost_so_far + cost_matrix[student][project]
            next_student = student + 1

            new_estimated_remaining_cost = calculate_lower_bound(
                cost_matrix,
                next_student=next_student,
                assigned_projects=new_assigned_projects,
            )
            new_bound = new_cost_so_far + new_estimated_remaining_cost

            # Bounding/pruning step:
            # If the best possible total cost from this child is already worse
            # than a complete solution we have found, we do not push it into
            # the heap. That skips the entire subtree rooted at this child.
            if new_bound >= best_cost:
                continue

            child = Node(
                bound=new_bound,
                current_student=next_student,
                assigned_projects=new_assigned_projects,
                cost_so_far=new_cost_so_far,
                estimated_remaining_cost=new_estimated_remaining_cost,
            )
            heapq.heappush(priority_queue, child)

    return best_assignment, best_cost


def print_solution(assignment: Tuple[int, ...], minimum_cost: int) -> None:
    """Print the optimal assignment and its total cost."""
    print("Optimal Assignment")
    print("-" * 50)

    for student_index, project_index in enumerate(assignment):
        print(f"Student {student_index + 1} assigned to Project {project_index + 1}")

    print("-" * 50)
    print(f"Minimum total preference cost: {minimum_cost}")


def main() -> None:
    """
    Program entry point.

    Rows represent students and columns represent projects.
    Lower numbers are better preferences.
    """
    preference_cost_matrix = [
        [3, 1, 4, 2, 6, 5],
        [2, 4, 6, 1, 3, 5],
        [5, 6, 1, 3, 2, 4],
        [4, 2, 5, 6, 1, 3],
        [6, 5, 3, 4, 2, 1],
        [1, 3, 2, 5, 4, 6],
    ]

    print_matrix(preference_cost_matrix)
    best_assignment, minimum_cost = solve_assignment_branch_and_bound(
        preference_cost_matrix
    )
    print_solution(best_assignment, minimum_cost)


if __name__ == "__main__":
    main()

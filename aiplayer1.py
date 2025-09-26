import numpy as np
import math

ROW_COUNT = 6
COLUMN_COUNT = 7
WINDOW_LENGTH = 4

def aiplayer1(board):
    #First check if we can win in the next move
    for col in get_valid_locations(board):
        #get the next open row in that column
        row = get_next_open_row(board, col)
        #create a temporary board to simulate the move
        temp_board = board.copy()
        #where 1 is our piece
        temp_board[row][col] = 1
        #If there is a winning move return that column
        if winning_move(temp_board, 1):
            return col
    #Then check if the opponent can win in the next move if they can block them
    for col in get_valid_locations(board):
        row = get_next_open_row(board, col)
        temp_board = board.copy()
        #where 2 is the opponent piece
        temp_board[row][col] = 2
        if winning_move(temp_board, 2):
            return col 
    #Else use minimax to pick up the best move with depth of 6
    col,_ = minimax(board, 5, -math.inf, math.inf, True)
    return col

#Get all the valid locations that a piece can be dropped
def get_valid_locations(board):
    valid_columns = []  #Create an empty list to store valid column numbers
    
    #Check each column one by one
    for column_number in range(COLUMN_COUNT):
        #Look at the top row of this column (ROW_COUNT-1 is the top)
        top_row_index = ROW_COUNT - 1
        
        #If the top spot is empty this column has space
        if board[top_row_index][column_number] == 0:
            valid_columns.append(column_number)  #Add this column to our list
    
    return valid_columns 
#We need to know the next open row in a column to simulate a move
def get_next_open_row(board, col):
    for r in range(ROW_COUNT):
        if board[r][col] == 0:
            return r
        
#Our minimax function with alpha-beta pruning (https://www.geeksforgeeks.org/dsa/minimax-algorithm-in-game-theory-set-4-alpha-beta-pruning/ )
# https://www.youtube.com/watch?v=rbmk1qtVEmg 
def minimax(board, depth, alpha, beta, maximizingPlayer):
    #Get all available positions
    available_position = get_valid_locations(board)
    #Check if the game is over win, lose or draw
    is_terminal = winning_move(board, 1) or winning_move(board, 2) or len(available_position) == 0
    #cheking for depth 0 or terminal node
    if depth == 0 or is_terminal:
        if winning_move(board, 1):   
            return (None, 1000000)
        elif winning_move(board, 2): 
            return (None, -1000000)
        else:  # Draw or depth reached: evaluate heuristically
            return (None, evaluate_board(board, 1))
    #if maximizing player
    if maximizingPlayer:
        #we are looking for the maximum value so we initialize to -infinity
        value = -math.inf
        #Randomly choose a column from available positions
        best_col = np.random.choice(available_position)
        #for each child node
        for col in available_position:
            #we will find the next open row in that column
            row = get_next_open_row(board, col)
            #we create a temporary board to simulate the move
            temporary_panel = board.copy()
            temporary_panel[row][col] = 1 #our piece
            #we set our next player to minimizing player 
            new_value = minimax(temporary_panel, depth-1, alpha, beta, False)[1]
            #if we find a value greater than the current value we update it with its column
            if new_value > value:
                value = new_value
                best_col = col
            #we try to maximize alpha so we update it if we find a greater value
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        #return our best column and its value
        return best_col, value
    else: # Minimizing player meaning opponent so we follow the same logic as above but opposite
        #we are looking for the minimum value so we initialize to +infinity
        value = math.inf
        #we randomly choose a column from available positions as 
        best_col = np.random.choice(available_position)
        for col in available_position:
            #we will find the next open row in that column
            row = get_next_open_row(board, col)
            #we create a temporary board to simulate the move
            temporary_panel = board.copy()
            temporary_panel[row][col] = 2 #opponent piece
            #we set our next player to maximizing player
            new_value = minimax(temporary_panel, depth-1, alpha, beta, True)[1]
            #if we find a value less than the current value we update it with its column
            if new_value < value:
                value = new_value
                best_col = col
            #we try to minimize beta so we update it if we find a smaller value
            beta = min(beta, value)
            if alpha >= beta:
                break
        #return our best column and its value
        return best_col, value

#Defining winning move 
def winning_move(board, piece):
    # Check horizontal locations for win
    for c in range(COLUMN_COUNT-3):
        for r in range(ROW_COUNT):
            if board[r][c] == piece and board[r][c+1] == piece and board[r][c+2] == piece and board[r][c+3] == piece:
                return True
    # Check vertical locations for win
    for c in range(COLUMN_COUNT):
        for r in range(ROW_COUNT-3):
            if board[r][c] == piece and board[r+1][c] == piece and board[r+2][c] == piece and board[r+3][c] == piece:
                return True
    # Check positively sloped diagonals
    for c in range(COLUMN_COUNT-3):
        for r in range(ROW_COUNT-3):
            if board[r][c] == piece and board[r+1][c+1] == piece and board[r+2][c+2] == piece and board[r+3][c+3] == piece:
                return True
    # Check negatively sloped diagonals
    for c in range(COLUMN_COUNT-3):
        for r in range(3, ROW_COUNT):
            if board[r][c] == piece and board[r-1][c+1] == piece and board[r-2][c+2] == piece and board[r-3][c+3] == piece:
                return True
    return False

#This function evaluates and returns scoring(https://roboticsproject.readthedocs.io/en/latest/ConnectFourAlgorithm.html)
def evaluate_window(window, player):
    score = 0
    opponent = 3 - player
    #winning move
    if window.count(player) == 4:
        score += 10000
    #three in a row and one empty space
    elif window.count(player) == 3 and window.count(0) == 1:
        score += 1000
    #two in a row and two empty spaces
    elif window.count(player) == 2 and window.count(0) == 2:
        score += 100
    #block opponent winning move
    if window.count(opponent) == 3 and window.count(0) == 1:
        score -= 1200
    #block opponent's two in a row
    elif window.count(opponent) == 2 and window.count(0) == 2:
        score -= 90
    return score

#This function evaluates the board state for the minimax algorithm   
def evaluate_board(board, piece):
    score = 0

    #Score horizontal
    for r in range(ROW_COUNT):
        #Create a list of the row to evaluate horizontal windows
        row_array = [int(i) for i in list(board[r,:])]
        #evaluate each window of 4 in the row, 
        for c in range(COLUMN_COUNT - 3):
            window = row_array[c:c+4]
            score += evaluate_window(window, piece)

    #Score vertical
    for c in range(COLUMN_COUNT):
        #Create a list of the column to evaluate vertical windows
        col_array = [int(i) for i in list(board[:,c])]
        #evaluate each window of 4 in the column
        for r in range(ROW_COUNT - 3):
            window = col_array[r:r+4]
            score += evaluate_window(window, piece)

    #Score positive diagonal
    for r in range(ROW_COUNT - 3):
        for c in range(COLUMN_COUNT - 3):
            #evaluate each window of 4 in the positive diagonal
            window = [board[r+i][c+i] for i in range(4)]
            score += evaluate_window(window, piece)

    #Score negative diagonal
    for r in range(3, ROW_COUNT):
        for c in range(COLUMN_COUNT - 3):
            #evaluate each window of 4 in the negative diagonal
            window = [board[r-i][c+i] for i in range(4)]
            score += evaluate_window(window, piece)
    
    #iterate through each column and give weights to the columns based on their strategic importance
    for c in range(COLUMN_COUNT):
        #get a list of the pieces in that column
        column_pieces = list(board[:, c])
        column_count = column_pieces.count(piece)
        #Score center column more as it is more strong strategically so we give it more weight *4
        if c == COLUMN_COUNT // 2:
            score += column_count * 6 
        #Score adjacent to center column as it is also strong so we give it weight *3
        elif c == COLUMN_COUNT // 2 - 1 or c == COLUMN_COUNT // 2 + 1:
            score += column_count * 3  
        #sore of the second and second last column as it is not that strong but still better than the corners
        elif c == COLUMN_COUNT // 2 - 2 or c == COLUMN_COUNT // 2 + 2:
            score += column_count * 1.5  
        #Weaker columns so we give them negative weight also ai tried to put pieces in these columns so it is a procurment
        elif c == 0 or c == COLUMN_COUNT - 1:
            score -= column_count * 3  
    return score





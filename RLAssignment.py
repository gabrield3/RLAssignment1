import random
import math
import matplotlib.pyplot as mpl
import seaborn as sb

random.seed(42)
numStocks = 10      # how many stocks simulated
riskAver = 0.1      # risk aversion
gamma = 0.5         # gamma value
tolerance = 0.001   # tolerance

terminalL = 100         # terminal state (end when sum less than this)
terminalH = 200         # terminal state (end when sum more than this)
listG = list(range(terminalL, terminalH, 10))
# Budget is in the 10s of dollars range between the terminal values

stockPrice = [100] * numStocks                              # price of the stock, starts at 100
rProb = [0.5, 0.6, 0.3, 0.1, 0.7, 0.8, 0.4, 0.5, 0.2, 0.9]
# probability stock price will be higher than day before
# IF NUMBER OF STOCKS CHANGE, THIS MUST BE CHANGED TOO


#
#       Environment Functions
#


def Step(x, actionVect):

    #random.seed(42)
    totalSum = x - terminalL
    wealthVect = [terminalL * i // sum(actionVect) for i in actionVect]
    # converts weights placed in budget into actual cash values
    terminus = False

    for i in range(numStocks):
        newStockPrice = stockPrice[i] * (1.2 if random.binomialvariate(n = 1, p = rProb[i]) == 1 else 0.9)
        # p% chance stock value will increase by 20%, 1-p% chance it drops by 10%
        stockReturn = (newStockPrice - stockPrice[i]) / stockPrice[i]
        stockPrice[i] = newStockPrice
        totalSum += wealthVect[i] * (1 + stockReturn)

    if totalSum < terminalL or totalSum >= terminalH: terminus = True

    return totalSum, terminus


def runSimulation(initIndex, greedPolicy, epsilon, fvGrid):
    # 1 episode / sweep
    # returns the states and utility of each state
    # greedPolicy is a list of len(listG) that determines the policy for state wi

    #random.seed(42)
    wealth = listG[initIndex]   # starting capital, also the state
    wi = initIndex
    rewardList = []
    terminus = False
    actionSpace = actionSpaces()
    steps = 0
    
    while(not terminus):
        greed = random.binomialvariate(n = 1, p = 1 - epsilon)  # if epsilon = 1, always explore, if 0, always greed
        policy = greedPolicy[wi]    # index of actionSpace that chooses policy
        
        if not greed: policy = random.randrange(len(actionSpace))

        reward, terminus = Step(wealth, actionSpace[policy])
        rewardList.append(Utility(reward))

        if fvGrid[policy][wi] == -1: fvGrid[policy][wi] = steps

        wealth = phiFunction(reward)
        wi = listG.index(wealth)
        steps += 1

    win = True if wealth > 150 else False

    return rewardList, steps, win


#
#       Question Functions
#


def valueIter():    # Question 1
    vList = [0] * len(listG)    # v value per state
    vTracker = [[0] for i in range(len(listG))]
    sweeps = 100                # stop when this many sweeps are reached
    actionSpace = actionSpaces()

    
    for k in range(sweeps):
        oldV = vList[0]
        
        for v in range(len(vList)):

            bestR = 0
            for a in range(len(actionSpace)):
                tempSum = listG[v] - terminalL
                wealthVect = [terminalL * i // sum(actionSpace[a]) for i in actionSpace[a]]
                
                for s in range(numStocks): tempSum += wealthVect[s] * (1.2 * rProb[s] + 0.9 * (1 - rProb[s]))

                if Utility(tempSum) > bestR: bestR = Utility(tempSum)

            newV = bestR + gamma * vList[v]
            vList[v] = newV
            vTracker[v].append(newV)

        if vList[0] - oldV < tolerance: break   # also stop when the difference is less than the tolerance

    
    sb.lineplot(vTracker[5])
    print(vTracker[5])
    mpl.xlabel("Iteration Number")
    mpl.ylabel("V of X0")
    mpl.show()


def policyIter():   # Question 2
    vList = [0] * len(listG)    # current evaluation of each state
    vTracker = [[0] for i in range(len(listG))]
    portfolioTracker = []
    actionSpace = actionSpaces()
    currPolicy = [actionSpace[0] for i in range(len(listG))]    # current policy for each Xo
    sweeps = 100                # stop when this many sweeps are reached

    for k in range(sweeps):
        oldV = vList[0]
        
        for v in range(len(vList)):
            newV, portfolio = evaluateState(listG[v], currPolicy[v], vList)
            portfolioTracker.append(portfolio)
            vList[v] = newV
            vTracker[v].append(newV)

            bestA = actionSpace[0]
            bestV = 0
            for a in range(len(actionSpace)):
                testV, _ = evaluateState(listG[v], actionSpace[a], vList)

                if testV > bestV:
                    bestA = a
                    bestV = testV

            currPolicy[v] = actionSpace[bestA]

        if vList[0] - oldV < tolerance: break

    sb.lineplot(vTracker[5])
    mpl.xlabel("Iteration Number")
    mpl.ylabel("V of X0")
    mpl.show()

    print(vTracker[5])
    print("The change in policy per iteration")
    for p in range(0, len(portfolioTracker), 10): print(portfolioTracker[p])


def monteCarlo():   # Question 3

    actionSpace = actionSpaces()
    vTracker = [[0] for i in range(len(listG))]    # counts simulations where first q(s,a) happens
    qaGrid = [[0] * len(listG) for i in range(len(actionSpace))]    # tracks value of each q(s,a)
    fvGrid = [[-1] * len(listG) for i in range(len(actionSpace))]   # tracks when the first q(s,a) is done
    vcGrid = [[0] * len(listG) for i in range(len(actionSpace))]    # counts simulations where first q(s,a) happens
    sweeps = 25
    meanWeeks = 0

    # explore start, fixed deterministic
    randA = random.randrange(len(actionSpace))
    randQ = random.randrange(len(listG))
    policyIndex = [randA] * len(listG)
    winCount = 0
    lossCount = 0
    
    for n in range(sweeps):

        rewardList, steps, win = runSimulation(randQ, policyIndex, 0, fvGrid)
        meanWeeks += steps
        if win: winCount += 1
        else: lossCount += 1
        
        for i in range(len(actionSpace)):
            for j in range(len(listG)):
                if fvGrid[i][j] != -1:
                    rewardG = sumRewards(rewardList, fvGrid[i][j])
                    vcGrid[i][j] += 1
                    qaGrid[i][j] = (qaGrid[i][j] * (vcGrid[i][j] - 1) + rewardG) / vcGrid[i][j]
                    # update sample mean

        # update v
        for i in range(len(vTracker)):
            vSum = 0
            for j in range(len(actionSpace)):
                if qaGrid[j][i] > 0:
                    vSum += qaGrid[j][i]

            vTracker[i].append(vSum / len(actionSpace))
                

        # update policy index
        for i in range(len(policyIndex)):
            bestAct = policyIndex[i]
            bestAV = 0
            
            for j in range(len(actionSpace)):
                if qaGrid[j][i] > bestAV:
                    bestAct = j
                    bestAV = qaGrid[j][i]

            policyIndex[i] = bestAct

        clearGrid(fvGrid, -1)

    sb.lineplot(vTracker[5])
    mpl.xlabel("Sweep Number")
    mpl.ylabel("V of X0")
    mpl.show()
    print("Wins:", winCount, "Losses:", lossCount, "Mean weeks:", meanWeeks/25)

    
    clearGrid(qaGrid, 0)
    clearGrid(vcGrid, 0)
    vTracker = [[0] for i in range(len(listG))]
    winCount = 0
    lossCount = 0
    meanWeeks = 0

    # fix epsilon = 0.1
    epsilon = 0.1
    policyIndex = [0] * len(listG)  # Initial policy all equal investment
    
    for n in range(sweeps):
        rewardList, steps, win = runSimulation(5, policyIndex, epsilon, fvGrid)
        meanWeeks += steps
        if win: winCount += 1
        else: lossCount += 1
        
        for i in range(len(actionSpace)):
            for j in range(len(listG)):
                if fvGrid[i][j] != -1:
                    rewardG = sumRewards(rewardList, fvGrid[i][j])
                    vcGrid[i][j] += 1
                    qaGrid[i][j] = (qaGrid[i][j] * (vcGrid[i][j] - 1) + rewardG) / vcGrid[i][j]
                    # update sample mean

        # update v
        for i in range(len(vTracker)):
            vSum = 0
            for j in range(len(actionSpace)):
                if qaGrid[j][i] > 0:
                    vSum += qaGrid[j][i]

            vTracker[i].append(vSum / len(actionSpace))
                

        # update policy index
        for i in range(len(policyIndex)):
            bestAct = policyIndex[i]
            bestAV = 0
            
            for j in range(len(actionSpace)):
                if qaGrid[j][i] > bestAV:
                    bestAct = j
                    bestAV = qaGrid[j][i]

            policyIndex[i] = bestAct

        clearGrid(fvGrid, -1)

    sb.lineplot(vTracker[5])
    mpl.xlabel("Sweep Number")
    mpl.ylabel("V of X0")
    mpl.show()
    print("Wins:", winCount, "Losses:", lossCount, "meanWeeks:", meanWeeks/25)
    
#
#       Helper Functions
#

def clearGrid(grid, resetVal):
    for i in range(len(grid)):
        for j in range(len(grid[i])):
            grid[i][j] = resetVal

def sumRewards(rList, t):
    gSum = 0
    for i in range(t, len(rList)):
        gSum = rList[i] + gSum * pow(gamma, i - t)

    return gSum


def actionSpaces():
    # The budget for investing is always terminalL, the action space is the same for any X
    # Each stock has a weight of 10, equal stock investments have a weight of 10 each
    # The action space will be investing into all stocks equally, and investing more into each stock

    actionSum = 10 * numStocks
    actionSpace = []
    actionSpace.append([10] * numStocks)        # Every stock invested equally
    
    for i in range(numStocks):
        stockWeights = [9] * numStocks          # Take 1 weight from every other stock and put it into one stock
        stockWeights[i] += numStocks            # add it into the action space
        actionSpace.append(stockWeights)

    """
    for i in range(numStocks):
        for j in range(i, numStocks):
            stockWeights = [8] * numStocks      # Take 2 weight from every other stock and put it into two stocks or invest even more into one
            stockWeights[i] += numStocks        # add it into the action space
            stockWeights[j] += numStocks
            actionSpace.append(stockWeights)
    """

    return actionSpace


def evaluateState(s, a, v):
    # function that evaluates the current state (policy iteration)
    tempSum = s - terminalL
    wealthVect = [terminalL * i // sum(a) for i in a]

    for s in range(numStocks): tempSum += wealthVect[s] * (1.2 * rProb[s] + 0.9 * (1 - rProb[s]))

    s1 = phiFunction(tempSum)
    v1 = v[listG.index(s1)]

    return Utility(tempSum) + gamma * v1, wealthVect


def phiFunction(r):
    # function that turns reward into next state

    x = listG[0]
    for i in listG:     # phi function
        if i <= r: x = i
        else: return x

    return (x // 10) * 10


def Utility(y):
    return 1 - math.exp(-riskAver * y)


def main():
    #actions = actionSpaces()
    #print("Action space (the numbers represent the weight placed in each stock that the budget will divide itself into):")
    #for a in actions: print(a)
    valueIter()
    policyIter()
    monteCarlo()

    
if __name__== "__main__":
    main()

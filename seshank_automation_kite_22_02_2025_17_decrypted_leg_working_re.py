#!/usr/bin/env python
# coding: utf-8

# In[359]:


import copy
import time
import kiteconnect
from kiteconnect import KiteConnect,KiteTicker,exceptions
import sys
import random
import numpy as np
import statistics as stat
import multiprocessing
from multiprocessing import Process ,Queue
import datetime
from datetime import timedelta
import traceback
import pandas as pd
import ta
from ta import *
import json
import math
import requests
import socket
#import talib
from itertools import groupby
# os.nice(20)
from collections import defaultdict, OrderedDict
from scipy import stats
import urllib3
from os import kill
from os import getpid
from signal import SIGKILL
import psutil
import pickle
import os
from dateutil.relativedelta import relativedelta
from requests.exceptions import ConnectionError, Timeout
import ast
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from qiskit.circuit.library import ZZFeatureMap
from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit.primitives import StatevectorSampler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
start_value = 0
def detect_position_flip(tradingsymbol, new_signal, positions_side):
	"""
	Detects whether a flip is required.

	positions_side: dict
		{"RELIANCE26MARFUT": "BUY", ...}

	new_signal: "BUY" or "SELL"
	"""

	current_side = positions_side.get(tradingsymbol)

	if current_side is None:
		return False, None  # no existing position

	if current_side != new_signal:
		return True, current_side  # flip required

	return False, None  # same side, no flip
MARKER_FILE = "ran_9am_today.txt"
def sleep_until_9am_once_per_day():
	now = datetime.datetime.now()
	today_str = now.strftime("%Y-%m-%d")

	# Check marker file
	if os.path.exists(MARKER_FILE):
		with open(MARKER_FILE, "r") as f:
			last_run_date = f.read().strip()
		if last_run_date == today_str:
			print("✅ 9 AM logic already executed today. Continuing...")
			return

	# Define today's 10 AM
	nine_am = now.replace(hour=9, minute=15, second=0, microsecond=0)

	# If current time is before 9 AM → sleep
	if now < nine_am:
		delta = nine_am - now
		total_seconds = int(delta.total_seconds())
		minutes, seconds = divmod(total_seconds, 60)

		print(f"⏳ Sleeping till 9:00 AM...")
		print(f"⏱️ Time remaining: {minutes} minutes {seconds} seconds")

		time.sleep(total_seconds)
# def adaptive_trend_flow(
# 	df: pd.DataFrame,
# 	length: int = 10,
# 	smooth_len: int = 14,
# 	sensitivity: float = 2.0,
# ):
# 	"""
# 	Core Adaptive Trend Flow logic translated from Pine Script.

# 	Returns DataFrame with:
# 	- basis
# 	- upper
# 	- lower
# 	- trend  (+1 / -1)
# 	- level  (active trailing level)
# 	"""

# 	high = df["high"]
# 	low = df["low"]
# 	close = df["close"]

# 	# --- Typical price (hlc3) ---
# 	typical = (high + low + close) / 3.0

# 	# --- Basis ---
# 	fast_ema = typical.ewm(span=length, adjust=False).mean()
# 	slow_ema = typical.ewm(span=length * 2, adjust=False).mean()
# 	basis = (fast_ema + slow_ema) / 2.0

# 	# --- Volatility bands ---
# 	vol = typical.rolling(length).std()
# 	smooth_vol = vol.ewm(span=smooth_len, adjust=False).mean()

# 	upper = basis + smooth_vol * sensitivity
# 	lower = basis - smooth_vol * sensitivity

# 	# --- Trend state machine (EXACT Pine behavior) ---
# 	trend = np.zeros(len(df), dtype=int)
# 	level = np.zeros(len(df))

# 	for i in range(len(df)):
# 		if i == 0:
# 			trend[i] = 1 if close.iloc[i] > basis.iloc[i] else -1
# 			level[i] = lower.iloc[i] if trend[i] == 1 else upper.iloc[i]
# 			continue

# 		if trend[i - 1] == 1:
# 			if close.iloc[i] < lower.iloc[i]:
# 				trend[i] = -1
# 				level[i] = upper.iloc[i]
# 			else:
# 				trend[i] = 1
# 				level[i] = lower.iloc[i]
# 		else:
# 			if close.iloc[i] > upper.iloc[i]:
# 				trend[i] = 1
# 				level[i] = lower.iloc[i]
# 			else:
# 				trend[i] = -1
# 				level[i] = upper.iloc[i]

# 	return pd.DataFrame(
# 		{
# 			"basis": basis,
# 			"upper": upper,
# 			"lower": lower,
# 			"trend_adp": pd.Series(trend, index=df.index),
# 			"level": level,
# 		},
# 		index=df.index,
	# )
def adaptive_trend_flow(
	df: pd.DataFrame,
	length: int = 10,
	smooth_len: int = 14,
	sensitivity: float = 2.0,
):
	"""
	Core Adaptive Trend Flow logic translated from Pine Script.

	Adds columns directly to df:
	- basis
	- upper
	- lower
	- trend_adp (+1 / -1)
	- level (active trailing level)
	- buy_signal
	- sell_signal
	"""

	high = df["high"]
	low = df["low"]
	close = df["close"]

	# --- Typical price (hlc3) ---
	typical = (high + low + close) / 3.0

	# --- Basis ---
	fast_ema = typical.ewm(span=length, adjust=False).mean()
	slow_ema = typical.ewm(span=length * 2, adjust=False).mean()
	basis = (fast_ema + slow_ema) / 2.0

	# --- Volatility bands ---
	vol = typical.rolling(length).std()
	smooth_vol = vol.ewm(span=smooth_len, adjust=False).mean()

	upper = basis + smooth_vol * sensitivity
	lower = basis - smooth_vol * sensitivity

	# --- Trend state machine ---
	trend = np.zeros(len(df), dtype=int)
	level = np.zeros(len(df))

	for i in range(len(df)):
		if i == 0:
			trend[i] = 1 if close.iloc[i] > basis.iloc[i] else -1
			level[i] = lower.iloc[i] if trend[i] == 1 else upper.iloc[i]
			continue

		if trend[i - 1] == 1:
			if close.iloc[i] < lower.iloc[i]:
				trend[i] = -1
				level[i] = upper.iloc[i]
			else:
				trend[i] = 1
				level[i] = lower.iloc[i]
		else:
			if close.iloc[i] > upper.iloc[i]:
				trend[i] = 1
				level[i] = lower.iloc[i]
			else:
				trend[i] = -1
				level[i] = upper.iloc[i]

	# --- Write indicator values ---
	df["basis"] = basis
	df["upper"] = upper
	df["lower"] = lower
	df["trend_adp"] = trend
	df["level"] = level

	# --- BUY / SELL SIGNALS (trend flip logic) ---
	df["buy_signal"] = (df["trend_adp"] == 1) & (df["trend_adp"].shift(1) == -1)
	df["sell_signal"] = (df["trend_adp"] == -1) & (df["trend_adp"].shift(1) == 1)

	# Optional: convert to int (0/1)
	# df["buy_signal"] = df["buy_signal"].astype(int)
	# df["sell_signal"] = df["sell_signal"].astype(int)

	return df

def memory_usage():
	process = psutil.Process()
	usage = process.memory_info().rss
	return usage

def ZLEMAX(close, period):
	if period >= 3:
		lag = (period - 1) // 2
	else:
		lag = 1
	emadata = close.astype(float) + (close.astype(float) - np.roll(close,lag).astype(float))
	n = len(close)
	zlema = np.full(n, np.nan)
	alpha = 2 / (period + 1)
	zlema[0] = emadata[0]
	for i in range(1, n):
		zlema[i] = (alpha * emadata[i]) + ((1 - alpha) * zlema[i - 1])
	zlema[:period+1] = np.nan
	return zlema


def wwma(values, n):
	"""
	 J. Welles Wilder's EMA 
	"""
	return values.ewm(alpha=1/n, adjust=False).mean()

def atr(df, n):
	data = df.copy()
	high = data['high']
	low = data['low']
	close = data['close']
	data['tr0'] = abs(high - low)
	data['tr1'] = abs(high - close.shift())
	data['tr2'] = abs(low - close.shift())
	tr = data[['tr0', 'tr1', 'tr2']].max(axis=1)
	atr = wwma(tr, n)
	return atr

def save_loop_state(filename, data):
	with open(filename, 'wb') as file:
		pickle.dump(data, file)

def load_loop_state(filename):
	if os.path.exists(filename):
		with open(filename, 'rb') as file:
			return pickle.load(file)
def load_state():
	if os.path.exists("load_loop_state.pkl"):
		with open("load_loop_state.pkl", "rb") as f:
			return pickle.load(f)
	return None

def complete_state():
	if os.path.exists("completed_loop_state.pkl"):
		with open("completed_loop_state.pkl", "rb") as f:
			return pickle.load(f)
	return None

def get_quotes(kite,instruments_list):
	quotes = kite.quote(instruments_list)
	# quote.put_nowait(quotes)
	return quotes

def calculate_fibonacci_pivot_points(df):
	"""
	Calculates Fibonacci pivot points.

	Args:
		high (float): The high price of the previous period.
		low (float): The low price of the previous period.
		close (float): The closing price of the previous period.

	Returns:
		dict: A dictionary containing the pivot point and support/resistance levels.
	"""
	pivot_point = (high + low + close) / 3.0
	diff = high - low

	# Calculate resistance levels
	r1 = pivot_point + diff * 0.382
	r2 = pivot_point + diff * 0.618
	r3 = pivot_point + diff * 1.000

	# Calculate support levels
	s1 = pivot_point - diff * 0.382
	s2 = pivot_point - diff * 0.618
	s3 = pivot_point - diff * 1.000

	return {
		"pivot_point": pivot_point,
		"resistance_1": r1,
		"resistance_2": r2,
		"resistance_3": r3,
		"support_1": s1,
		"support_2": s2,
		"support_3": s3,
	}

class TrackedDict(dict):
	def __init__(self, *args, **kwargs):
		super().__init__(*args, **kwargs)
		self.changes = []

	def __setitem__(self, key, value):
		self.changes = []
		if key in self:
			if self[key] != value:
			  self.changes.append(("update", key, self[key], value))
		else:
			self.changes.append(("add", key, value))
		super().__setitem__(key, value)

	def __delitem__(self, key):
		self.changes = []
		self.changes.append(("delete", key, self[key]))
		super().__delitem__(key)

	def update(self, other=(), **kwargs):
		if isinstance(other, dict):
			for k, v in other.items():
				self[k] = v
		else:
			for k, v in other:
				self[k] = v
		for k, v in kwargs.items():
			self[k] = v

	def clear(self):
		self.changes = []
		for key in self:
			self.changes.append(("delete", key, self[key]))
		super().clear()

	def get_changes(self):
		return self.changes
def get_adaptive_trend_px_signal(df):
	# Safety check
	if len(df) < 2:
		return None

	current_trend = df["trend_adp"].iloc[-1]
	previous_trend = df["trend_adp"].iloc[-2]

	# Protect against NaN
	if pd.isna(current_trend) or pd.isna(previous_trend):
		return None

	if current_trend == 1 and previous_trend == -1:
		return "BUY"

	elif current_trend == -1 and previous_trend == 1:
		return "SELL"

	return None
def liquidity(df):
	df["liquidity"] = df["volume"] * df["close"]
	return df


def extract_qnn_features(df):

    """
    Features:
        Last 5 candles (15-minute)

    Target:
        Buy/Sell signal for next 15-minute candle
    """

    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    feature_cols = [
        'buy_signal','sell_signal','liquidity','atr','volume',
        'zlema_5','slices_atr_5','maxi_5','volatility_5','trend_1_5','trend_2_5','close'
    ]

    X = []
    y = []

    last_candle_times = []
    prediction_candle_times = []

    # start from 5th candle
    for i in range(5, len(df)-1):

        last5 = df.iloc[i-5:i]

        # feature vector
        features = last5[feature_cols].values.flatten()

        close_T = df.iloc[i]["close"]
        close_T1 = df.iloc[i+1]["close"]

        # signal
        if close_T1 > close_T:
            signal = 1
        elif close_T1 < close_T:
            signal = -1
        else:
            signal = 0

        X.append(features)
        y.append(signal)

        last_candle_times.append(df.iloc[i]["date"])
        prediction_candle_times.append(df.iloc[i+1]["date"])

    X = np.array(X)
    y = np.array(y)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    return X, y, scaler, last_candle_times, prediction_candle_times
def create_labels(X, y):
    
    last_close = X[:, -1]   # assuming close is the 3rd feature from end of flattened vector
    
    labels = (y > last_close).astype(int)
    
    return labels
def strategy(first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,kite,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list):
	#CHANGED IT TO TEST
	# ---- RESET LOOP STATE AT START OF DAY ----
	if datetime.datetime.now().time() < datetime.time(9,16):
		if os.path.exists("load_loop_state.pkl"):
			os.remove("load_loop_state.pkl")

	# ---- EXISTING LOGIC ----
	if load_state():
		data = load_state()
		start_value = data['start_value']
	else:
		print("start_value=0")
		start_value = 0
	positions_side = {}  
	instrument_token_dict=defaultdict(list)
	if load_state():
		data = load_state()
		start_value = data['start_value']
		# REMOVE
		# os.remove("load_loop_state.pkl")
	else:
		print("start_value=0")
		start_value = 0
	instruments_list = list()

	#CHANGE THESE FOR REAL WORLD
	if  datetime.datetime.today().weekday() in range(0,6):
		if datetime.datetime.today().time()>=datetime.time(9,00):
			# print("global_kite_last_order_placed={}".format(global_kite_last_order_placed),flush=True)
			# print("global_kite_transaction_type={}".format(global_kite_transaction_type),flush=True)
			# print("order_price={}".format(order_price),flush=True)
			# print("kite_profit_inside={}".format(kite_profit),flush=True)                       
			# print("order_number={}".format(order_number),flush=True)
			for k,v in exchanges_dict.items():
				if v[1] ==True:
					kite_instruments = kite.instruments(exchange = str(k))
					for line in kite_instruments:
						instruments_dict[line['tradingsymbol']] =line
						instrument_token_dict[line['instrument_token']]=line
			instruments_list.append([k for k,v in instruments_dict.items()])
			for i in range(start_value,len(instruments_list[0])):
				try:
					# print("KEYS={}".format((instruments_list[0][i])),flush=True)
					# print("Counter={}".format(i))
					
					# print("X={}".format(instruments_dict[str(instruments_list[i])]),flush=True)
					instrument_token = instruments_dict[instruments_list[0][i]]['instrument_token']
					# instrument_token = 112703495
					# print("KEYS={}".format(instruments_dict[instruments_list[0][i]]))
					expiry = instruments_dict[instruments_list[0][i]]['expiry']
					tradingsymbol = instruments_dict[instruments_list[0][i]]['tradingsymbol']
					exchange = instruments_dict[instruments_list[0][i]]['exchange']
					segment = instruments_dict[instruments_list[0][i]]['segment']
					instrument_type = instruments_dict[instruments_list[0][i]]['instrument_type']
					name = instruments_dict[instruments_list[0][i]]['name']
					tick_size = instruments_dict[instruments_list[0][i]]['tick_size']
					lot_size = instruments_dict[instruments_list[0][i]]['lot_size']
					if instrument_type=="FUT":
						value_5= kite.historical_data(instrument_token, from_date, to_date, interval_5)
						df=pd.DataFrame(value_5)
						df['instrument_token'] = instrument_token
						df['expiry'] = expiry
						df['tradingsymbol'] = tradingsymbol
						df['exchange'] = exchange
						df['segment'] = segment
						df['instrument_type'] = instrument_type
						df['name'] = name
						##########################################################
						length_5 = 70
						mult_5 = float(1.2)
						df['zlema_5'] = ZLEMAX(df['close'],70)
						df['slices_atr_5']= atr(df,70)
						df['maxi_5'] = df['slices_atr_5'].max()
						df['volatility_5'] = df['maxi_5']*mult_5
						df['trend_1_5'] = (df['zlema_5'] + df['volatility_5'])
						df['trend_2_5'] = (df['zlema_5'] - df['volatility_5'])
						trend_1_5 = df['trend_1_5'].iloc[-1]
						trend_2_5 = df['trend_2_5'].iloc[-1]
						zlema_5 = df['zlema_5'].iloc[-1]

						df = adaptive_trend_flow(df,length = 10,smooth_len =  14,sensitivity = float(1.0))
						# df = df.join(pdf)
						# # Create previous trend column
						# df["trend_prev"] = df["trend_adp"].shift(1)

						# # --- BUY: bearish -> bullish flip + close above basis ---
						# df["buy_signal"] = (
						# 	(df["trend_prev"] == -1) &
						# 	(df["trend_adp"] == 1) &
						# 	(df["close"] > df["basis"])
						# )

						# # --- SELL: bullish -> bearish flip + close below basis ---
						# df["sell_signal"] = (
						# 	(df["trend_prev"] == 1) &
						# 	(df["trend_adp"] == -1) &
						# 	(df["close"] < df["basis"])
						# )

						# # Clean NaNs
						# df["buy_signal"] = df["buy_signal"].fillna(False)
						# df["sell_signal"] = df["sell_signal"].fillna(False)

						# print(df)
						# print("BUY={},SELL={}".format(df["buy_signal"].iloc[-1],df["sell_signal"].iloc[-1]))
						# #####################################################################################
						# signalHigh_5 = 0
						# signalLow_5 = 0
						# print("{}\n{}\n{}\n".format(trend_1_5,trend_2_5,df['close'].iloc[-1]))
						ltp = kite.ltp(["{}:{}".format(str(exchange),tradingsymbol)])
						#CHANGE THIS
						# ===== MANUAL BUY EXECUTION =====
						if final_ins_buy_manual is not None:
							if tradingsymbol in final_ins_buy_manual:

								global_kite_transaction_type = "BUY"

								info = {
									"exchange": exchange,
									"tradingsymbol": tradingsymbol,
									"transaction_type": "BUY",
									"variety": "regular",
									"product": "NRML",
									"order_type": "MARKET",
									"quantity": lot_size,
									"instrument_token": instrument_token,
									"expiry": expiry,
								}

								order_param_basket[name].append(info)

								basket_orders_dict[name].append([
									instruments_list[0][i],
									ltp,
									df["close"].iloc[-1],
									df["close"].iloc[-1],
									info
								])

								basket_orders_list.append(str(tradingsymbol) + "_MANUAL_BUY")

								continue
						# ===== END MANUAL BUY =====

						if (df['date'].iloc[-1].day==datetime.date.today().day):
							# print("HURAYYYYYYYYYYYYYYYYYY")
							#CHANGE THIS FOR LATER EXPIRY ONES
							if expiry =='' or(expiry.month < datetime.date.today().month+2): 
								if tradingsymbol!="close":
									# print("LEVEL_2")
									if df['volume'].iloc[-1]>=0:
										# print("LEVEL_3")
										# print(tradingsymbol)
										# print(trend_1_5,trend_2_5,zlema_5[-1],df["close"].iloc[-1])
										if not ((instrument_type=="CE") or (instrument_type=="PE")):
											df['mask_1_5'] = df['close'] < df['trend_1_5']
											df['mask_2_5'] = df['close'] > df['trend_2_5']
											df['crossover_1_5'] = df['mask_1_5']!=df['mask_1_5'].shift(1)
											df['crossover_2_5'] = df['mask_2_5']!=df['mask_2_5'].shift(1)
																# print(df)
											current_signal = None

											# if df['buy_signal'].iloc[-1]:
											# if df['buy_signal'].iloc[-1]:
										    
										# 	current_signal = "BUY"
										# 	atr_val = df['slices_atr_5'].iloc[-1]
										#     entry_price = ltp

										#     stop_loss = entry_price - (1.5 * atr_val)

										#     current_signal = "BUY"
										# if (df["close"].iloc[-1]) > trend_1_5:
										
											#crossover_points = df['crossover].index
											# df['crossover_1_5'].where(df['crossover_1_5']==True).last_valid_index()
											#if (df['crossover_1_5'].iloc[-1]==True) or (df['crossover_1_5'].iloc[-3]==True):
											# print(df)
											# print(df.iloc[df.index[df['crossover_1_5'].where(df['crossover_1_5']==True).last_valid_index()-1]])
											# if (df.index[-1]==df['crossover_1_5'].where(df['crossover_1_5']==True).last_valid_index()):
											# if (df['crossover_1_5'].where(df['crossover_1_5']==True).last_valid_index()>=df.index[-1]-2):			
												# if (float(df["close"].iloc[-1]) > float(signalHigh_5)) and float(signalHigh_5)!=0:
													# if signalHigh_5/signalLow_5<=1:
												# print("ENTERING THE DUNGEON_1",flush=True)
											if df['buy_signal'].iloc[-1] == True and df["trend_adp"].iloc[-1] == 1:
												value_15= kite.historical_data(instrument_token, from_date, to_date, interval_15)
												px=pd.DataFrame(value_15)
												px['instrument_token'] = instrument_token
												px['expiry'] = expiry
												px['tradingsymbol'] = tradingsymbol
												px['exchange'] = exchange
												px['segment'] = segment
												px['instrument_type'] = instrument_type
												px['name'] = name
												##########################################################
												# print("expiry={}".format(expiry))
												length_15 = 70
												mult_15 = float(1.2)
												px['zlema_15'] = ZLEMAX(px['close'],70)
												px['slices_atr_15']= atr(px,70)
												# px['maxi_15'] = px['slices_atr_15'].max()
												px['volatility_15'] =px['slices_atr_15']*mult_15
												px['trend_1_15'] = (px['zlema_15'] + px['volatility_15'])
												px['trend_2_15'] = (px['zlema_15'] - px['volatility_15'])
												trend_1_15 = px['trend_1_15'].iloc[-1]
												trend_2_15 = px['trend_2_15'].iloc[-1]
												zlema_15 = px['zlema_15'].iloc[-1]

												px = adaptive_trend_flow(px, length=10, smooth_len=14, sensitivity=float(1.0))
												px = liquidity(px)
												px_signal = get_adaptive_trend_px_signal(px)


												# if df['buy_signal'].iloc[-1] and px_signal == "BUY":
												if px['buy_signal'].iloc[-1]==True:
													##################################################################################
													X, y, scaler,last_candle_times, prediction_candle_times = extract_qnn_features(px)
													close_col = X[:, -1].reshape(-1,1)
													X_no_close = np.delete(X, -1, axis=1)
													mask = ~np.isnan(X_no_close).any(axis=1)
													X_no_close = X_no_close[mask]
													y = y[mask]
													close_col = close_col[mask]
													X_final = np.hstack([X_no_close, close_col])
													num_features = 8

													feature_map = ZZFeatureMap(
													    feature_dimension=num_features,
													    reps=2,
													    entanglement="linear"
													)
													sampler = StatevectorSampler()

													quantum_kernel = FidelityQuantumKernel(
													    feature_map=feature_map
													)
													y_train = create_labels(X_final, y)
													X_train, X_test, y_train, y_test = train_test_split(
													    X_final,
													    y_train,
													    test_size=0.2,
													    shuffle=False
													)
													kernel_train = quantum_kernel.evaluate(X_train)

													svc = SVC(kernel="precomputed")

													svc.fit(kernel_train, y_train)
													latest_sample = X_final[-1].reshape(1,-1)

													kernel_latest = quantum_kernel.evaluate(latest_sample, X_train)

													prediction = svc.predict(kernel_latest)
													kernel_test = quantum_kernel.evaluate(X_test, X_train)
													accuracy = svc.score(kernel_test, y_test)
													latest_sample = X_final[-1].reshape(1, -1)

													# Kernel against training set (correct ✅)
													kernel_latest = quantum_kernel.evaluate(latest_sample, X_train)
													confidence = svc.decision_function(kernel_latest)[0]

													print("Prediction:", prediction)
													print("Confidence:", confidence)
													# Prediction
													prediction = svc.predict(kernel_latest)[0]

													print("Latest Sample Prediction:", prediction)
													if svc_signal==1 and confidence>=2:
													##################################################################################################################################################
														print(tradingsymbol)
														print("PX SIGNAL:", px_signal, type(px_signal))
													
														global_kite_transaction_type = "BUY"
														info = {
																	"exchange": exchange,
																	"tradingsymbol": tradingsymbol,
																	"transaction_type": "BUY",
																	"variety": "regular",
																	"product": "NRML",
																	"order_type": "MARKET",
																	"quantity": lot_size,
																	"instrument_token":instrument_token,
																	"expiry":expiry,

																	}
														order_param_basket[name].append(info)
														basket_orders_dict[name].append([instruments_list[0][i],ltp,df["close"].iloc[-1],px["close"].iloc[-1],info])
														basket_orders_list.append(str(tradingsymbol)+"_"+str(trend_1_15)+"_"+str(trend_2_15)+"_"+str(zlema_15))
														# print("order_param_basket={}".format(order_param_basket))
													else:
														
														info = {
																	"exchange": exchange,
																	"tradingsymbol": tradingsymbol,
																	"transaction_type": "BUY",
																	"variety": "regular",
																	"product": "NRML",
																	"order_type": "MARKET",
																	"quantity": lot_size,
																	"instrument_token":instrument_token,
																	"expiry":expiry
																	}
														avoided_list_names_dict[name].append(instruments_list[0][i])
														avoided_list_symbols.append(str(tradingsymbol))
														continue
												else:
													
													info = {
																"exchange": exchange,
																"tradingsymbol": tradingsymbol,
																"transaction_type": "BUY",
																"variety": "regular",
																"product": "NRML",
																"order_type": "MARKET",
																"quantity": lot_size,
																"instrument_token":instrument_token,
																"expiry":expiry
																}
													avoided_list_names_dict[name].append(instruments_list[0][i])
													avoided_list_symbols.append(str(tradingsymbol))
													continue
											elif df['sell_signal'].iloc[-1] == True:
												# elif df['sell_signal'].iloc[-1]:
												# elif df['sell_signal'].iloc[-1]:
												     
												# current_signal = "SELL"
												# atr_val = df['slices_atr_5'].iloc[-1]
												# entry_price = ltp

												# stop_loss = entry_price + (1.5 * atr_val)
												# print(df)
												# if df["close"].iloc[-1] < trend_2_5:
													
												# print(df)
												# print(df.iloc[df['crossover_2_5'].where(df['crossover_2_5']==True).last_valid_index()-1])
												# if (df.index[-1]==df['crossover_2_5'].where(df['crossover_2_5']==True).last_valid_index()):
												# if (df['crossover_2_5'].where(df['crossover_2_5']==True).last_valid_index()>=df.index[-1]-2):
												# elif (float(df["close"].iloc[-1]) < float(signalLow_5)) and float(signalLow_5)!=0:
													# if (df['crossover_2_5'].iloc[-1]==True) or (df['crossover_2_5'].iloc[-3]==True):
												# print("ENTERING THE DUNGEON_3",flush=True)
												# print(df)
												value_15= kite.historical_data(instrument_token, from_date, to_date, interval_15)
												px=pd.DataFrame(value_15)
												px['instrument_token'] = instrument_token
												px['expiry'] = expiry
												px['tradingsymbol'] = tradingsymbol
												px['exchange'] = exchange
												px['segment'] = segment
												px['instrument_type'] = instrument_type
												##########################################################
												length_15 = 70
												mult_15 = float(1.2)
												px['zlema_15'] = ZLEMAX(px['close'],70)
												px['slices_atr_15']= atr(px,70)
												# px['maxi_15'] = px['slices_atr_15'].max()
												px['volatility_15'] = px['slices_atr_15']*mult_15
												px['trend_1_15'] = (px['zlema_15'] + px['volatility_15'])
												px['trend_2_15'] = (px['zlema_15'] - px['volatility_15'])
												trend_1_15=px['trend_1_15'].iloc[-1]
												trend_2_15=px['trend_2_15'].iloc[-1]
												zlema_15 = px['zlema_15'].iloc[-1]
												px = adaptive_trend_flow(px,length = 10,smooth_len =  14,sensitivity = float(1.0))
												px = liquidity(px)
												px_signal = get_adaptive_trend_px_signal(px)

												# if df['sell_signal'].iloc[-1] and px_signal == "SELL":
												if px['sell_signal'].iloc[-1] ==True:
													print(tradingsymbol)
													print("PX SIGNAL:", px_signal, type(px_signal))
													# print("YESESSS")
													# print("YYYYYY")
													# print(trend_1_15,trend_2_15,zlema_15,px['close'].iloc[-1])
													# if (float(px["close"].iloc[-1]) < float(signalLow_15)) and float(signalLow_15)!=0:
													# if px["close"].iloc[-1]< trend_2_15:
													# if float(df["close"].iloc[-1]) < (float(zlema_5[-1])- float(volatility_5)):
													# if (float(px["high"].iloc[-1])/ float(px["close"].iloc[-1]))<1.0:
													# print("Adding_order_param_basket",flush=True)
													global_kite_transaction_type = "SELL"
													print(tradingsymbol)
													if px['sell_signal'].iloc[-1] ==True :
														##################################################################################
														X, y, scaler,last_candle_times, prediction_candle_times = extract_qnn_features(px)
														close_col = X[:, -1].reshape(-1,1)
														X_no_close = np.delete(X, -1, axis=1)
														mask = ~np.isnan(X_no_close).any(axis=1)
														X_no_close = X_no_close[mask]
														y = y[mask]
														close_col = close_col[mask]
														X_final = np.hstack([X_no_close, close_col])
														num_features = 8

														feature_map = ZZFeatureMap(
														    feature_dimension=num_features,
														    reps=2,
														    entanglement="linear"
														)
														sampler = StatevectorSampler()

														quantum_kernel = FidelityQuantumKernel(
														    feature_map=feature_map
														)
														y_train = create_labels(X_final, y)
														X_train, X_test, y_train, y_test = train_test_split(
														    X_final,
														    y_train,
														    test_size=0.2,
														    shuffle=False
														)
														kernel_train = quantum_kernel.evaluate(X_train)

														svc = SVC(kernel="precomputed")

														svc.fit(kernel_train, y_train)
														latest_sample = X_final[-1].reshape(1,-1)

														kernel_latest = quantum_kernel.evaluate(latest_sample, X_train)

														prediction = svc.predict(kernel_latest)
														kernel_test = quantum_kernel.evaluate(X_test, X_train)
														accuracy = svc.score(kernel_test, y_test)
														latest_sample = X_final[-1].reshape(1,-1)

														kernel_latest = quantum_kernel.evaluate(latest_sample, X_train)
														confidence = svc.decision_function(kernel_latest)[0]

														print("Prediction:", prediction)
														print("Confidence:", confidence)
														prediction = svc.predict(kernel_latest)
														svc_signal = prediction[0]
														if svc_signal==0 and confidence<=-2:
														#####################
															# print("ENTERING THE DUNGEON_4",flush=True)
															info = {
																		"exchange": exchange,
																		"tradingsymbol": tradingsymbol,
																		"transaction_type": "SELL",
																		"variety": "regular",
																		"product": "NRML",
																		"order_type": "MARKET",
																		"quantity": lot_size,
																		"instrument_token":instrument_token,
																		"expiry":expiry
																		}
															order_param_basket[name].append(info)
															basket_orders_dict[name].append([instruments_list[0][i],ltp,df["close"].iloc[-1],px["close"].iloc[-1],info])
															basket_orders_list.append(str(tradingsymbol)+"_"+str(trend_1_15)+"_"+str(trend_2_15)+"_"+str(zlema_15))
															# print("order_param_basket={}".format(order_param_basket))
														else:
															
															info = {
																		"exchange": exchange,
																		"tradingsymbol": tradingsymbol,
																		"transaction_type": "BUY",
																		"variety": "regular",
																		"product": "NRML",
																		"order_type": "MARKET",
																		"quantity": lot_size,
																		"instrument_token":instrument_token,
																		"expiry":expiry
																		}
															avoided_list_names_dict[name].append(instruments_list[0][i])
															avoided_list_symbols.append(str(tradingsymbol))
															continue
													else:
														
														info = {
																	"exchange": exchange,
																	"tradingsymbol": tradingsymbol,
																	"transaction_type": "BUY",
																	"variety": "regular",
																	"product": "NRML",
																	"order_type": "MARKET",
																	"quantity": lot_size,
																	"instrument_token":instrument_token,
																	"expiry":expiry
																	}
														avoided_list_names_dict[name].append(instruments_list[0][i])
														avoided_list_symbols.append(str(tradingsymbol))
														continue
																		
											else:
												
												info = {
															"exchange": exchange,
															"tradingsymbol": tradingsymbol,
															"transaction_type": "BUY",
															"variety": "regular",
															"product": "NRML",
															"order_type": "MARKET",
															"quantity": lot_size,
															"instrument_token":instrument_token,
															"expiry":expiry
															}
												avoided_list_names_dict[name].append(instruments_list[0][i])
												avoided_list_symbols.append(str(tradingsymbol))
												continue
													
											

										# else:
											
										# 	info = {
										# 				"exchange": exchange,
										# 				"tradingsymbol": tradingsymbol,
										# 				"transaction_type": "BUY",
										# 				"variety": "regular",
										# 				"product": "NRML",
										# 				"order_type": "MARKET",
										# 				"quantity": lot_size,
										# 				"instrument_token":instrument_token,
										# 				"expiry":expiry
										# 				}
										# 	avoided_list_names_dict[name].append(instruments_list[0][i])
										# 	avoided_list_symbols.append(str(tradingsymbol))
										# 	continue
									
								
												# else:
												# 	info = {
												# 			"exchange": exchange,
												# 			"tradingsymbol": tradingsymbol,
												# 			"transaction_type": "SELL",
												# 			"variety": "regular",
												# 			"product": "NRML",
												# 			"order_type": "MARKET",
												# 			"quantity": lot_size,
												# 			"instrument_token":instrument_token,
												# 			"expiry":expiry
												# 			}
												# 	avoided_list_names_dict[name].append(instruments_list[0][i])
												# 	avoided_list_symbols.append(str(tradingsymbol))
												# 	continue
											# else:
											# 	info = {
											# 			"exchange": exchange,
											# 			"tradingsymbol": tradingsymbol,
											# 			"transaction_type": "SELL",
											# 			"variety": "regular",
											# 			"product": "NRML",
											# 			"order_type": "MARKET",
											# 			"quantity": lot_size,
											# 			"instrument_token":instrument_token,
											# 			"expiry":expiry
											# 			}
											# 	avoided_list_names_dict[name].append(instruments_list[0][i])
											# 	avoided_list_symbols.append(str(tradingsymbol))
											# 	continue
										else:
											info = {
													"exchange": exchange,
													"tradingsymbol": tradingsymbol,
													"transaction_type": "SELL",
													"variety": "regular",
													"product": "NRML",
													"order_type": "MARKET",
													"quantity": lot_size,
													"instrument_token":instrument_token,
													"expiry":expiry
													}
											avoided_list_names_dict[name].append(instruments_list[0][i])
											avoided_list_symbols.append(str(tradingsymbol))
											continue
										# else:
										# 	info = {
										# 			"exchange": exchange,
										# 			"tradingsymbol": tradingsymbol,
										# 			"transaction_type": "BUY",
										# 			"variety": "regular",
										# 			"product": "NRML",
										# 			"order_type": "LIMIT",
										# 			"quantity": lot_size,
										# 			"instrument_token":instrument_token,
										# 			"expiry":expiry
										# 			}
										# 	avoided_list_names_dict[name].append(instruments_list[0][i])
										# 	avoided_list_symbols.append(str(tradingsymbol))
										# 	continue
									else:
										info = {
												"exchange": exchange,
												"tradingsymbol": tradingsymbol,
												"transaction_type": "BUY",
												"variety": "regular",
												"product": "NRML",
												"order_type": "LIMIT",
												"quantity": lot_size,
												"instrument_token":instrument_token,
												"expiry":expiry
											}
										avoided_list_names_dict[name].append(instruments_list[0][i])
										avoided_list_symbols.append(str(tradingsymbol))
										continue
								else:
									info = {
											"exchange": exchange,
											"tradingsymbol": tradingsymbol,
											"transaction_type": "BUY",
											"variety": "regular",
											"product": "NRML",
											"order_type": "LIMIT",
											"quantity": lot_size,
											"instrument_token":instrument_token,
											"expiry":expiry
											}
									avoided_list_names_dict[name].append(instruments_list[0][i])
									avoided_list_symbols.append(str(tradingsymbol))
									# print("Wrong_expiry={}".format(expiry))
									continue
							else:
								info = {
										"exchange": exchange,
										"tradingsymbol": tradingsymbol,
										"transaction_type": "BUY",
										"variety": "regular",
										"product": "NRML",
										"order_type": "LIMIT",
										"quantity": lot_size,
										"instrument_token":instrument_token,
										"expiry":expiry
										}
								avoided_list_names_dict[name].append(instruments_list[0][i])
								avoided_list_symbols.append(str(tradingsymbol))
								# print("Wrong_expiry={}".format(expiry))
								continue
						else:
							info = {
									"exchange": exchange,
									"tradingsymbol": tradingsymbol,
									"transaction_type": "BUY",
									"variety": "regular",
									"product": "NRML",
									"order_type": "LIMIT",
									"quantity": lot_size,
									"instrument_token":instrument_token,
									"expiry":expiry
									}
							avoided_list_names_dict[name].append(instruments_list[0][i])
							avoided_list_symbols.append(str(tradingsymbol))
							# print("Wrong_expiry={}".format(expiry))
							continue
					else:
						info = {
								"exchange": exchange,
								"tradingsymbol": tradingsymbol,
								"transaction_type": "BUY",
								"variety": "regular",
								"product": "NRML",
								"order_type": "LIMIT",
								"quantity": lot_size,
								"instrument_token":instrument_token,
								"expiry":expiry
								}
						avoided_list_names_dict[name].append(instruments_list[0][i])
						avoided_list_symbols.append(str(tradingsymbol))
						# print("Wrong_expiry={}".format(expiry))
				except KeyError as I:
					# print(I)
					continue
				# except IndexError as J:
				# 	print(J)
				# 	continue
				#CHECK WHAT IS THE RIGHT WAY TO RESTART
				except kiteconnect.exceptions.GeneralException as k:
					print(k)
					var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
					loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
					
					for index,value in enumerate(var_list):
						data[value] = loop_par_list[index]
					filename = "load_loop_state.pkl"
					save_loop_state(filename, data)
					#RESTART THE SCRIPT
					start_time = datetime.datetime.today().hour
					TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
					chat_id = "8439217985"
					message_profit = "Restarted_-3"
					url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
					requests.get(url).json() # this sends the message
					python=sys.executable
					print(message_profit,flush=True)
					os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
				except kiteconnect.exceptions.DataException as K:
					start_value = i
					var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
					loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
					
					for index,value in enumerate(var_list):
						data[value] = loop_par_list[index]
					filename = "load_loop_state.pkl"
					save_loop_state(filename, data)
					#RESTART THE SCRIPT
					start_time = datetime.datetime.today().hour
					TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
					chat_id = "8439217985"
					message_profit = "Restarted_-3"
					url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
					requests.get(url).json() # this sends the message
					python=sys.executable
					print(message_profit,flush=True)
					os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))

				except kiteconnect.exceptions.NetworkException as L:
					start_value = i
					var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
					loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
					
					for index,value in enumerate(var_list):
						data[value] = loop_par_list[index]
					filename = "load_loop_state.pkl"
					save_loop_state(filename, data)
					#RESTART THE SCRIPT
					start_time = datetime.datetime.today().hour
					TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
					chat_id = "8439217985"
					message_profit = "Restarted_-2"
					url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
					requests.get(url).json() # this sends the message
					python=sys.executable
					time.sleep(3600)
					print(message_profit,flush=True)
					os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))

				except requests.exceptions.ReadTimeout as M:
					start_value = i
					var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
					loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
					
					for index,value in enumerate(var_list):
						data[value] = loop_par_list[index]
					filename = "load_loop_state.pkl"
					save_loop_state(filename, data)
					#RESTART THE SCRIPT
					start_time = datetime.datetime.today().hour
					TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
					chat_id = "8439217985"
					message_profit = "Restarted_-1"
					url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
					requests.get(url).json() # this sends the message
					python=sys.executable
					print(message_profit,flush=True)
					os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
				except kiteconnect.exceptions.PermissionException as N:
					start_value = i
					var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
					loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
					
					for index,value in enumerate(var_list):
						data[value] = loop_par_list[index]
					filename = "load_loop_state.pkl"
					save_loop_state(filename, data)
					#RESTART THE SCRIPT
					start_time = datetime.datetime.today().hour
					TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
					chat_id = "8439217985"
					message_profit = "password_resetted_for_the_day_1. Try relogin!!!"
					url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
					requests.get(url).json() # this sends the message
				except KeyboardInterrupt:
					sys.exit("Keyboard Interrupt")

				except urllib3.exceptions.NameResolutionError as f:
					print(f)
					start_value = i
					var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
					loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
					
					for index,value in enumerate(var_list):
						data[value] = loop_par_list[index]
					filename = "load_loop_state.pkl"
					save_loop_state(filename, data)
					#RESTART THE SCRIPT

					TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
					chat_id = "8439217985"
					message_profit = "Restarted_0"
					url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
					requests.get(url).json() # this sends the message
					python=sys.executable
					print(message_profit,flush=True)
					time.sleep(10)
					os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
				except requests.exceptions.ConnectionError as g:
					print(g)
					start_value = i
					var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
					loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
					
					for index,value in enumerate(var_list):
						data[value] = loop_par_list[index]
					filename = "load_loop_state.pkl"
					save_loop_state(filename, data)
					#RESTART THE SCRIPT

					TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
					chat_id = "8439217985"
					message_profit = "Restarted_1"
					url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
					requests.get(url).json() # this sends the message
					python=sys.executable
					print(message_profit,flush=True)
					time.sleep(10)
					os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))

					# sys.exit("HHHHHH")
				except urllib3.exceptions.NameResolutionError as h:
					print(h)
					start_value = i
					var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
					loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
					
					for index,value in enumerate(var_list):
						data[value] = loop_par_list[index]
					filename = "load_loop_state.pkl"
					save_loop_state(filename, data)
					#RESTART THE SCRIPT

					TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
					chat_id = "8439217985"
					message_profit = "Restarted_2"
					url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
					requests.get(url).json() # this sends the message
					python=sys.executable
					print(message_profit,flush=True)
					time.sleep(10)
					os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
				except socket.gaierror as i:
					print(i)
					start_value = i
					var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
					loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
					
					for index,value in enumerate(var_list):
						data[value] = loop_par_list[index]
					filename = "load_loop_state.pkl"
					save_loop_state(filename, data)
					#RESTART THE SCRIPT

					TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
					chat_id = "8439217985"
					message_profit = "Restarted_3"
					url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
					requests.get(url).json() # this sends the message
					python=sys.executable
					print(message_profit,flush=True)
					time.sleep(10)
					os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))

				except requests.exceptions.Timeout as e:
					print(f"Timeout error: {e}")
					start_value = i
					var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
					loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
					
					for index,value in enumerate(var_list):
						data[value] = loop_par_list[index]
					filename = "load_loop_state.pkl"
					save_loop_state(filename, data)
					#RESTART THE SCRIPT

					TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
					chat_id = "8439217985"
					message_profit = "Restarted_4"
					url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
					requests.get(url).json() # this sends the message
					python=sys.executable
					print(message_profit,flush=True)
					time.sleep(10)
					os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
				except requests.exceptions.HTTPError as e:
					print(f"HTTP error: {e}")
					start_value = i
					var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
					loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
					
					for index,value in enumerate(var_list):
						data[value] = loop_par_list[index]
						filename = "load_loop_state.pkl"
					save_loop_state(filename, data)
					#RESTART THE SCRIPT

					TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
					chat_id = "8439217985"
					message_profit = "Restarted_5"
					url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
					requests.get(url).json() # this sends the message
					python=sys.executable
					print(message_profit,flush=True)
					time.sleep(10)
					os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
				except OSError as e:
					print(e)
					start_value = i
					var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
					loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
					
					for index,value in enumerate(var_list):
						data[value] = loop_par_list[index]
						filename = "load_loop_state.pkl"
					save_loop_state(filename, data)
					#RESTART THE SCRIPT

					TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
					chat_id = "8439217985"
					message_profit = "Restarted_6"
					url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
					requests.get(url).json() # this sends the message
					python=sys.executable
					print(message_profit,flush=True)
					time.sleep(10)
					os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
			
			
			print("Updated_id",flush=True)
			print("Done making Order params basket_1",flush=True)
			return first_time,instrument_token_dict,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,kite,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list
				
		else:
			TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
			chat_id = "8439217985"
			message_profit = "Trading_time_up_P_andL_{}".format(kite_profit)
			url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
			requests.get(url).json()
			print(message_profit,flush=True)
			df = 0
			final_state=False
			# sys.exit("Final state reached")
			return first_time,instrument_token_dict,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,kite,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list

	else:
		TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
		chat_id = "8439217985"
		message_profit = "Weekend_started!!_P&L={}".format(kite_profit)
		url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
		requests.get(url).json()
		print(message_profit,flush=True)
		df = 0
		final_state = False
		# sys.exit("Final state reached")
		return first_time,instrument_token_dict,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,kite,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list	
########################################################################################################    


# In[360]:
if __name__=='__main__':
	def start():
		try:
			# Example usage
			before_memory = memory_usage()
			filename = str(sys.argv[1])
			loaded_state = load_loop_state(filename)
			api_key = ''
			api_secret=""
			access_token=''
			kite = KiteConnect(api_key=api_key)
			kite_ticker=KiteTicker(api_key=api_key,access_token=access_token)
			# proxies = {
			#   'http': 'http://proxy.blisc.in:3128',
			#   'https': 'https://proxy.blisc.in:3128',
			# }   
			kite.__init__(api_key=api_key,timeout=1000000)
			kite_ticker.__init__(api_key=api_key,access_token=access_token,reconnect=True,reconnect_max_tries=300,reconnect_max_delay=6,connect_timeout=100000000)
			kite.set_access_token(access_token) 
			to_date = datetime.datetime.today().strftime('%Y-%m-%d')
			from_date = (datetime.datetime.today() - relativedelta(months=1)).strftime('%Y-%m-%d')
			interval_5 = "10minute"
			interval_15 = "15minute"
			#########################################
			kite_profit = loaded_state['kite_profit']
			order_price = loaded_state['order_price']
			order_number = loaded_state['order_number']
			quantity = loaded_state['quantity']
			global_kite_transaction_type = loaded_state['global_kite_transaction_type']
			global_kite_last_order_placed = loaded_state['global_kite_last_order_placed']
			basket_orders_dict = loaded_state['basket_orders_dict']
			order_param_basket = loaded_state['order_param_basket']
			avoided_list_symbols = loaded_state['avoided_list_symbols']
			avoided_list_names_dict = loaded_state['avoided_list_names_dict']
			basket_orders_list = loaded_state['basket_orders_list']
			total = loaded_state['total']
			var_list = loaded_state['var_list']
			loop_par_list = loaded_state['loop_par_list']
			initial_id = loaded_state['initial_id']
			current_id = loaded_state['current_id']
			cash = loaded_state['cash']
			orders_to_execute_dict= loaded_state['orders_to_execute_dict']
			keys_to_remove = loaded_state['keys_to_remove']
			avoided_list_names_dict = loaded_state['avoided_list_names_dict']
			margin_error_dict = loaded_state['margin_error_dict']
			start_value = loaded_state['start_value']
			instruments = loaded_state['instruments']
			quote_error_dict = loaded_state['quote_error_dict']
			manual_list = loaded_state['manual_list']
			orders_complete_execute = loaded_state['orders_complete_execute']
			instruments_considered = loaded_state['instruments_considered']
			final_ins_buy = loaded_state["final_ins_buy"]
			id_first = loaded_state['id_first']
			id_second = loaded_state['id_second']
			instruments_dict = loaded_state['instruments_dict'] 
			order_status_dict = loaded_state['order_status_dict']
			dict_changes_dict = loaded_state['dict_changes_dict']
			done_dict = loaded_state['done_dict']
			waiting_dict = loaded_state['waiting_dict']
			exchanges_dict = loaded_state['exchanges_dict']
			final_state = loaded_state['final_state']
			final_ins_sell = loaded_state['final_ins_sell']
			final_ins_buy_manual = loaded_state['final_ins_buy_manual']
			first_time = loaded_state['first_time']
			#########################################
			start_time = datetime.datetime.today().hour
			print("start_time={}".format(start_time),flush=True)
			# while True:
			print("ManuaL_list={}".format(manual_list))
			running_time = datetime.datetime.today().hour
			print("Running_time={}".format(running_time),flush=True)				
			#CHECK WHAT LEVEL THE RETENTION OF VARIABLES IS HAPPENING
			var_list = []
			loop_par_list = []
			data ={}
			buyers_dict = defaultdict(list)
			buyers_list = []
			strike_price_dict = defaultdict(list)
			final_dict = {}
			chosen_option_dict= {}
			delete_list = []
			delete_waiting_list = set()
			delete_final_list = set()
			ins_sell = set()
			waiting_list = set()
			# print("final_ins_buy_start={}".format(final_ins_buy))
			if complete_state:
				first_time,instrument_token_dict,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,kite,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list = strategy(first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,kite,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list)
				# df,px,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,kite,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list = strategy_new(final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,kite,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list)

			if final_state:
				var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
				loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
				
				for index,value in enumerate(var_list):
					data[value] = loop_par_list[index]
				filename = "completed_loop_state.pkl"
				save_loop_state(filename, data)
				sys.exit("Final_state_achieved")
			# print("final_ins_buy_start_2={}".format(final_ins_buy))
			# ################################################################
			try:
				cash = kite.margins(segment="equity")["available"]['live_balance']
			except kiteconnect.exceptions.NetworkException as L:
				
				var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
				loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
				
				for index,value in enumerate(var_list):
					data[value] = loop_par_list[index]
				filename = "completed_loop_state.pkl"
				save_loop_state(filename, data)
				#RESTART THE SCRIPT
				start_time = datetime.datetime.today().hour
				TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
				chat_id = "8439217985"
				message_profit = "Restarted_-2"
				url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
				requests.get(url).json() # this sends the message
				python=sys.executable
				time.sleep(3600)
				print(message_profit,flush=True)
				os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
			except kiteconnect.exceptions.GeneralException as N:
				print(N)
						
				var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
				loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
				
				for index,value in enumerate(var_list):
					data[value] = loop_par_list[index]
					filename = "completed_loop_state.pkl"
				save_loop_state(filename, data)
				#RESTART THE SCRIPT

				TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
				chat_id = "8439217985"
				message_profit = "Restarted_6"
				url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
				requests.get(url).json() # this sends the message
				python=sys.executable
				print(message_profit,flush=True)
				time.sleep(10)
				os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
			except kiteconnect.exceptions.PermissionException as O:
				print(O)
				start_time = datetime.datetime.today().hour
				TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
				chat_id = "8439217985"
				message_profit = "Password_resetted_for_the_day_2. Try relogin!!!"
				url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
				requests.get(url).json() # this sends the message
				sys.exit(message_profit)
			# except kiteconnect.exceptions.InputException as x:
			# 	print(x)
			# 	
				
			# 	var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
			# 	loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
				
			# 	for index,value in enumerate(var_list):
			# 		data[value] = loop_par_list[index]
			# 		filename = "completed_loop_state.pkl"
			# 	save_loop_state(filename, data)
			# 	#RESTART THE SCRIPT

			# 	TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
			# 	chat_id = "8439217985"
			# 	message_profit = "Restarted_6"
			# 	url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
			# 	requests.get(url).json() # this sends the message
			# 	python=sys.executable
			# 	print(message_profit,flush=True)
			# 	time.sleep(10)
			# 	os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
			var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
			loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
			for index,value in enumerate(var_list):
				data[value] = loop_par_list[index]
			filename = "completed_loop_state.pkl"
			save_loop_state(filename, data)
			##############################################
			for key,value in order_param_basket.items():	
				orders_to_execute_dict[key] = value[0]['transaction_type']
			current_id = id(order_param_basket)
			for key in keys_to_remove:
				try:
					del orders_to_execute_dict[key]
					del order_param_basket[key]
					del basket_orders_dict[key]
				except:
					continue
			for key, value in orders_to_execute_dict.items():
				for ele in avoided_list_names_dict[key]:
					if instruments_dict[ele]['instrument_type']=="CE" or instruments_dict[ele]['instrument_type']=="PE": 
						buyers_dict[str(instruments_dict[ele]['strike'])].append(ele)
						strike_price_dict[key].append(instruments_dict[ele]['strike'])

			# print("BUYERS_DICT={}".format(buyers_dict))

			####################################################################
			for k,v in strike_price_dict.items():
				for key, val in basket_orders_dict.items():
					loose = basket_orders_dict[k][0][1]
					for x,y in loose.items():
						chosen_option = min(v, key=lambda x:abs(x-y['last_price']))
						chosen_option_dict[k] = chosen_option
						for value in buyers_dict[str(chosen_option)]:
							if k in value:
								if orders_to_execute_dict[k] =="BUY":
									if value.endswith("CE"):
										#CHANGE THIS
										if instruments_dict[value]['expiry'].month== datetime.date.today().month or instruments_dict[value]['expiry'].month== datetime.date.today().month+1:
											final_dict[k]= [value,instruments_dict[value]['instrument_token']]
											instruments_considered[instruments_dict[value]['instrument_token']] = [k,value]
								if orders_to_execute_dict[k] =="SELL":
									if value.endswith("PE"):
										#CHANGE THIS
										if instruments_dict[value]['expiry'].month== datetime.date.today().month or instruments_dict[value]['expiry'].month== datetime.date.today().month+1:
											final_dict[k]= [value,instruments_dict[value]['instrument_token']]
											instruments_considered[instruments_dict[value]['instrument_token']] = [k,value]
			print("instruments_considered={}".format(instruments_considered))
			if initial_id==False:
				dict_changes_dict = TrackedDict(final_dict)	
			if initial_id==True:
				for k,v in final_dict.items():
					try:
						dict_changes_dict[k] = v
					except KeyError as error:
						print(error)
						delete_list.apped(k)
			print("delete_list={}".format(delete_list))
			if delete_list!=[]:
				for element in delete_list:
					del dict_changes_dict[k]
			# print("\nNew_dict_changes_dict_first={}\n".format(dict_changes_dict),flush=True)
			##################################################################################
			#TRY WITH TRY AND EXCEPT INSIDE ALL KITE MODULES AND NEED TO RESTART From complete loop file to restart the order placing process. Check if all the entities in final_ins_dict are complete and in either waiting or done dicts.
			try:
##############################################################################################################################################################################
				while kite.positions()['net']!= [] :
					positions = kite.positions()['net']
					if first_time:
						("\nRECURSIVE\n")
						done_dict = defaultdict(list)
						for x in positions:
							if x['pnl'] !=0:
								if x['quantity'] != 0:

									done_dict[x['tradingsymbol']] = [
										x['average_price'],
										x['quantity'],
										x['last_price'],
										x['pnl'],
										x['close_price'],
										instruments_dict[x['tradingsymbol']]['name'],
										instruments_dict[x['tradingsymbol']]['instrument_token'],
										x['tradingsymbol']
									]

									kite_profit += x['pnl']

									instrument_token = x['instrument_token']
									tradingsymbol   = x['tradingsymbol']
									qty             = x['quantity']

									# ==============================
									# 🎯 HARD SL / TARGET (Optional)
									# ==============================

									if x['last_price'] >= 1.20 * x['average_price']:
										final_ins_sell[y[6]] = [
										value['instrument_token'],
										instrument_token_dict[value['instrument_token']]['tradingsymbol'],
										value['last_price'],
										value['close_price'],
										value['depth']['sell'][-1]['price'],
										value['depth']['sell'][-1]['price']
									]
									elif x['last_price'] <= 0.80 * x['average_price']:
										final_ins_sell[y[6]] = [
										value['instrument_token'],
										instrument_token_dict[value['instrument_token']]['tradingsymbol'],
										value['last_price'],
										value['close_price'],
										value['depth']['sell'][-1]['price'],
										value['depth']['sell'][-1]['price']
											]
							else:
								continue
					for sym,val in final_ins_sell.items():
						if instruments_dict[val[3]]['exchange']=="NFO":
							try:
								order_id = kite.place_order(tradingsymbol=instrument_token_dict[val[3]['instrument_token']]['tradingsymbol'], exchange=instruments_dict[val[3]]['exchange'], quantity=instruments_dict[val[3]]['lot_size'], transaction_type='SELL', order_type="LIMIT",price=value[2], product="NRML", variety='regular',validity="TTL",validity_ttl=5)
								
							except kiteconnect.exceptions.InputException as k:
								print(k)
								pass
							except kiteconnect.exceptions.GeneralException as k:
								print(k)
								pass
					if positions!=[]:
						first_time = True
					else:
						first_time = False
#################################################################################################################################################
				kite_profit = 0

				done_dict = defaultdict(list)
				for x in kite.positions()['net']:
					if x['quantity'] != 0:

						done_dict[x['tradingsymbol']] = [
							x['average_price'],
							x['quantity'],
							x['last_price'],
							x['pnl'],
							x['close_price'],
							instruments_dict[x['tradingsymbol']]['name'],
							instruments_dict[x['tradingsymbol']]['instrument_token'],
							x['tradingsymbol']
						]

						kite_profit += x['pnl']

						instrument_token = x['instrument_token']
						tradingsymbol   = x['tradingsymbol']
						qty             = x['quantity']

	##################################################################################################################################################
						print("\n FLIP LOGIC\n")
						remove_list =[]
						for k, v in final_dict.items():

							print("k={},v={}".format(k, v))

							for  z, y in done_dict.items():

								print("z={},y={}".format(x, y))

								# match by name
								if str(y[5]) == str(k):

									print("Level_1")

									# check instrument type mismatch
									if str(instrument_token_dict[v[1]]['instrument_type']) != str(instrument_token_dict[y[6]]['instrument_type']):

										print("Level_2")

										quote = get_quotes(kite, str(y[6]))

										for key, value in quote.items():

											final_ins_sell[y[6]] = [
												value['instrument_token'],
												instrument_token_dict[value['instrument_token']]['tradingsymbol'],
												value['last_price'],
												value['close_price'],
												value['depth']['sell'][-1]['price'],
												value['depth']['sell'][-1]['price']
											]

										# # remove from buy basket
										# try:
										# 	del final_ins_buy[y[6]]
										# except KeyError:
										# 	pass

										remove_list.append(z)
						for x in remove_list:
							try:
								del done_dict[x]
							except KeyError as k:

								print(k)
								continue

						# ====================================================================================================================================================================================
						# ==============================
						# 🎯 HARD SL / TARGET
						# ==============================

						# if x['last_price'] >= 1.20 * x['average_price']:
						# 	final_ins_sell[instrument_token] = [
						# 		instrument_token,
						# 		tradingsymbol,
						# 		x['last_price'],
						# 		x['close_price']
						# 	]

						# elif x['last_price'] <= 0.80 * x['average_price']:
						# 	final_ins_sell[instrument_token] = [
						# 		instrument_token,
						# 		tradingsymbol,
						# 		x['last_price'],
						# 		x['close_price']
						# 	]
					
					
#######################################################################################################################################
			except kiteconnect.exceptions.NetworkException as L:	
				var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
				loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
				
				for index,value in enumerate(var_list):
					data[value] = loop_par_list[index]
				filename = "completed_loop_state.pkl"
				save_loop_state(filename, data)
				#RESTART THE SCRIPT
				start_time = datetime.datetime.today().hour
				TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
				chat_id = "8439217985"
				message_profit = "Restarted_-2"
				url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
				requests.get(url).json() # this sends the message
				python=sys.executable
				time.sleep(3600)
				print(message_profit,flush=True)
				os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
			except kiteconnect.exceptions.GeneralException as N:
				print(N)
						
				var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
				loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
				
				for index,value in enumerate(var_list):
					data[value] = loop_par_list[index]
					filename = "completed_loop_state.pkl"
				save_loop_state(filename, data)
				#RESTART THE SCRIPT

				TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
				chat_id = "8439217985"
				message_profit = "Restarted_6"
				url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
				requests.get(url).json() # this sends the message
				python=sys.executable
				print(message_profit,flush=True)
				time.sleep(10)
				os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
			except kiteconnect.exceptions.PermissionException as O:
				print(O)
				start_time = datetime.datetime.today().hour
				TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
				chat_id = "8439217985"
				message_profit = "Password_resetted_for_the_day_2. Try relogin!!!"
				url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
				requests.get(url).json() # this sends the message
				sys.exit(message_profit)
			# except kiteconnect.exceptions.InputException as x:
			# 	print(x)
			# 	
				
			# 	var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
			# 	loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
				
			# 	for index,value in enumerate(var_list):
			# 		data[value] = loop_par_list[index]
			# 		filename = "completed_loop_state.pkl"
			# 	save_loop_state(filename, data)
			# 	#RESTART THE SCRIPT

			# 	TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
			# 	chat_id = "8439217985"
			# 	message_profit = "Restarted_6"
			# 	url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
			# 	requests.get(url).json() # this sends the message
			# 	python=sys.executable
			# 	print(message_profit,flush=True)
			# 	time.sleep(10)
			# 	os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
			except kiteconnect.exceptions.DataException as d:
				print(d)
				
				var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
				loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
				
				for index,value in enumerate(var_list):
					data[value] = loop_par_list[index]
					filename = "completed_loop_state.pkl"
				save_loop_state(filename, data)
				#RESTART THE SCRIPT

				TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
				chat_id = "8439217985"
				message_profit = "Restarted_6"
				url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
				requests.get(url).json() # this sends the message
				python=sys.executable
				print(message_profit,flush=True)
				time.sleep(10)
				os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
			#############################################################################################
			# for k,v in done_dict.items():
			# 	try:
			# 		if (dict_changes_dict[v[5]][0]==k) or (dict_changes_dict[v[5]][0][-2:])==k[-2:]:
			# 			del dict_changes_dict[v[5]]
			# 			del final_dict[v[5]]
			# 	except KeyError as k:
			# 		print(k)
			# 		continue

			# ##############################################
			print("dict_changes_dict={}".format(dict_changes_dict))
			for key, value in dict_changes_dict.items():
				if final_ins_buy_manual==[] or not(final_ins_buy_manual):
					instruments.append(value[1])
				else:
					for k in final_ins_buy_manual:
						instruments.append(k)
					instruments.extend(k)

			################################################
			if initial_id==True:
				initial_id=False
				if dict_changes_dict.get_changes:
					print("dict_changes_dict.changes={}".format(dict_changes_dict.changes))
					start_time = datetime.datetime.today().hour
					TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
					chat_id = "8439217985"
					message_profit = "CHANGES_IN_FINAL_DICT={}".format(dict_changes_dict.changes)
					url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
					requests.get(url).json()
					
			elif initial_id==False:
				initial_id= True
			 # this sends the message
			total = 0
			# try:
				# for key,value in dict_changes_dict.items():
				

				# 	print(instruments_dict[value[0]]['exchange'])
				# 	order_margin = kite.basket_order_margins([{
				# 									"exchange": str(instruments_dict[value[0]]['exchange']),
				# 									"tradingsymbol": str(value[0]),
				# 									"transaction_type": "BUY",
				# 									"variety": "regular",
				# 									"product": "NRML",
				# 									"order_type": "MARKET",
				# 									"quantity": instruments_dict[value[0]]['lot_size']
				# 									}])
				# 	# print("order_margin={}".format(order_margin))
				# 	total += order_margin['final']['total']
				# 	if total > 400000:
				# 		print("Max capital limit reached. Ignoring further orders.")
				# 		break
			try:

				for key,value in dict_changes_dict.items():

					exchange = instruments_dict[value[0]]['exchange']

					order_margin = kite.basket_order_margins([{
						"exchange": str(exchange),
						"tradingsymbol": str(value[0]),
						"transaction_type": "BUY",
						"variety": "regular",
						"product": "NRML",
						"order_type": "MARKET",
						"quantity": instruments_dict[value[0]]['lot_size']
					}])

					margin_required = order_margin['final']['total']

					# ---- CAPITAL CHECK ----
					if total + margin_required > 2000000:
						print("Max capital limit reached. Ignoring further orders.")
						break

					total += margin_required
			except kiteconnect.exceptions.NetworkException as L:
				
				var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
				loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
				
				for index,value in enumerate(var_list):
					data[value] = loop_par_list[index]
				filename = "completed_loop_state.pkl"
				save_loop_state(filename, data)
				#RESTART THE SCRIPT
				start_time = datetime.datetime.today().hour
				TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
				chat_id = "8439217985"
				message_profit = "Restarted_-2"
				url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
				requests.get(url).json() # this sends the message
				python=sys.executable
				time.sleep(3600)
				print(message_profit,flush=True)
				os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
			except kiteconnect.exceptions.GeneralException as N:
				print(N)
						
				var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
				loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
				
				for index,value in enumerate(var_list):
					data[value] = loop_par_list[index]
					filename = "completed_loop_state.pkl"
				save_loop_state(filename, data)
				#RESTART THE SCRIPT

				TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
				chat_id = "8439217985"
				message_profit = "Restarted_6"
				url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
				requests.get(url).json() # this sends the message
				python=sys.executable
				print(message_profit,flush=True)
				time.sleep(10)
				os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
			except kiteconnect.exceptions.PermissionException as O:
				print(O)
				start_time = datetime.datetime.today().hour
				TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
				chat_id = "8439217985"
				message_profit = "Password_resetted_for_the_day_2. Try relogin!!!"
				url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
				requests.get(url).json() # this sends the message
				sys.exit(message_profit)
			# except kiteconnect.exceptions.InputException as x:
			# 	print(x)
			# 	
				
			# 	var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
			# 	loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
				
			# 	for index,value in enumerate(var_list):
			# 		data[value] = loop_par_list[index]
			# 		filename = "completed_loop_state.pkl"
			# 	save_loop_state(filename, data)
			# 	#RESTART THE SCRIPT

			# 	TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
			# 	chat_id = "8439217985"
			# 	message_profit = "Restarted_6"
			# 	url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
			# 	requests.get(url).json() # this sends the message
			# 	python=sys.executable
			# 	print(message_profit,flush=True)
			# 	time.sleep(10)
			# 	os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
			except kiteconnect.exceptions.DataException as d:
				print(d)
				
				var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
				loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
				
				for index,value in enumerate(var_list):
					data[value] = loop_par_list[index]
					filename = "completed_loop_state.pkl"
				save_loop_state(filename, data)
				#RESTART THE SCRIPT

				TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
				chat_id = "8439217985"
				message_profit = "Restarted_6"
				url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
				requests.get(url).json() # this sends the message
				python=sys.executable
				print(message_profit,flush=True)
				time.sleep(10)
				os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
			except:
				raise
			try:
				# if final_ins_buy_manual==[]:
				# 	if instruments!=[]:
				# 		quote = get_quotes(kite,instruments)
				# 		for k,v in quote.items():
				# 			final_ins_buy[v['instrument_token']]=[v['instrument_token'],instrument_token_dict[v['instrument_token']]['tradingsymbol'],v['last_price'],v['ohlc']['close'],v['depth']['sell'][-1]['price'],v['depth']['sell'][-1]['price']]
				# else:
				# 	if not final_ins_buy_manual or final_ins_buy_manual==[]:
				# 		quote = get_quotes(kite,manual_list)
				# 		for k,v in quote.items():
				# 			final_ins_buy[v['instrument_token']]=[v['instrument_token'],instrument_token_dict[v['instrument_token']]['tradingsymbol'],v['last_price'],v['ohlc']['close'],v['depth']['sell'][-1]['price'],v['depth']['sell'][-1]['price']]

				final_ins_buy = {}

				# If manual override exists → use it
				if final_ins_buy_manual:   # Not empty
					quote = get_quotes(kite, manual_list)

				# Otherwise use auto instruments
				elif instruments:
					quote = get_quotes(kite, instruments)

				else:
					quote = {}

				# Populate final_ins_buy if we got quotes
				for k, v in quote.items():

					token = v['instrument_token']
					symbol = instrument_token_dict[token]['tradingsymbol']
					exchange = instrument_token_dict[token]['exchange']
					lot_size = instruments_dict[symbol]['lot_size']

					order_margin = kite.basket_order_margins([{
						"exchange": exchange,
						"tradingsymbol": symbol,
						"transaction_type": "BUY",
						"variety": "regular",
						"product": "NRML",
						"order_type": "MARKET",
						"quantity": lot_size
					}])

					margin_required = order_margin['final']['total']

					# ---- CAPITAL FILTER ----
					# if total + margin_required > 400000:
					#     print("Skipping", symbol, "capital limit reached")
					#     continue

					total += margin_required

					# ---- ONLY EXISTING INSERTION ----
					final_ins_buy[token] = [
						token,
						symbol,
						v['last_price'],
						v['ohlc']['close'],
						v['depth']['sell'][-1]['price'],
						v['depth']['sell'][-1]['price']
					]
			except kiteconnect.exceptions.NetworkException as L:
				
				var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
				loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
				
				for index,value in enumerate(var_list):
					data[value] = loop_par_list[index]
				filename = "completed_loop_state.pkl"
				save_loop_state(filename, data)
				#RESTART THE SCRIPT
				start_time = datetime.datetime.today().hour
				TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
				chat_id = "8439217985"
				message_profit = "Restarted_-2"
				url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
				requests.get(url).json() # this sends the message
				python=sys.executable
				time.sleep(3600)
				print(message_profit,flush=True)
				os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
			except kiteconnect.exceptions.GeneralException as N:
				print(N)
				
				var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
				loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
				
				for index,value in enumerate(var_list):
					data[value] = loop_par_list[index]
					filename = "completed_loop_state.pkl"
				save_loop_state(filename, data)
				#RESTART THE SCRIPT

				TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
				chat_id = "8439217985"
				message_profit = "Restarted_6"
				url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
				requests.get(url).json() # this sends the message
				python=sys.executable
				print(message_profit,flush=True)
				time.sleep(10)
				os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
			except kiteconnect.exceptions.PermissionException as O:
				print(O)
				start_time = datetime.datetime.today().hour
				TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
				chat_id = "8439217985"
				message_profit = "Password_resetted_for_the_day_2. Try relogin!!!"
				url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
				requests.get(url).json() # this sends the message
				sys.exit(message_profit)
			# except kiteconnect.exceptions.InputException as x:
				# print(x)
	
				
				# var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
				# loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
				
				# for index,value in enumerate(var_list):
				# 	data[value] = loop_par_list[index]
				# 	filename = "completed_loop_state.pkl"
				# save_loop_state(filename, data)
				# #RESTART THE SCRIPT

				# TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
				# chat_id = "8439217985"
				# message_profit = "Restarted_6"
				# url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
				# requests.get(url).json() # this sends the message
				# python=sys.executable
				# print(message_profit,flush=True)
				# time.sleep(10)
				# os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
			except kiteconnect.exceptions.DataException as d:
				print(d)
				
				var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
				loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
				
				for index,value in enumerate(var_list):
					data[value] = loop_par_list[index]
					filename = "completed_loop_state.pkl"
				save_loop_state(filename, data)
				#RESTART THE SCRIPT

				TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
				chat_id = "8439217985"
				message_profit = "Restarted_6"
				url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
				requests.get(url).json() # this sends the message
				python=sys.executable
				print(message_profit,flush=True)
				time.sleep(10)
				os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
			except:
				raise
			
			######################################################################
			
			# #ONLY TEST CASE
			# for k,v in done_dict.items():
			# 	for key, value in final_ins_buy.items():
			# 		if final_ins_buy_manual:
			# 			# print('name={}'.format(instruments_dict[value[1]]['name']))
			# 			if v[5]!= instruments_dict[value[1]]['name']:
			# 				delete_final_list.add(key)
			# 			elif v[5]== instruments_dict[value[1]]['name']:
			# 				if instruments_dict[k]['instrument_type'] == instruments_dict[value[1]]['instrument_type']:
			# 					delete_final_list.add(key)

			# 				elif instruments_dict[k]['instrument_type'] != instruments_dict[value[1]]['instrument_type']:
			# 					delete_final_list.add(key)
			# 					ins_sell.add(k)
			# 		else:
			# 			if instruments_dict[value[1]]['name'] in final_ins_buy_manual:
			# 				# print('name_2={}'.format(instruments_dict[value[1]]['name']))
			# 				if v[5]!= instruments_dict[value[1]]['name']:
			# 					delete_final_list.add(key)
			# 				elif v[5]== instruments_dict[value[1]]['name']:
			# 					if instruments_dict[k]['instrument_type'] == instruments_dict[value[1]]['instrument_type']:
			# 						delete_final_list.add(key)
			# 					elif instruments_dict[k]['instrument_type'] != instruments_dict[value[1]]['instrument_type']:
			# 						delete_final_list.add(key)
			# 						ins_sell.add(k)
			# for x in delete_final_list:
			# 	del final_ins_buy[x]
			
			########################################
			#ADD QUOTES FOR INS SELL
			try:
				if ins_sell:
					for x in ins_sell:
						quote = get_quotes(kite,x)
						for k,v in quote.items():
							# final_ins_sell[v['instrument_token']]=[v['instrument_token'],instrument_token_dict[v['instrument_token']]['tradingsymbol'],v['last_price'],v['close_price']]	
							final_ins_sell[[v['instrument_token'],
							instrument_token_dict[v['instrument_token']]['tradingsymbol'],
							v['last_price'],
							v['close_price'],
							v['depth']['sell'][-1]['price'],
							v['depth']['sell'][-1]['price']]]
			except kiteconnect.exceptions.NetworkException as L:
				
				var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
				loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
				
				for index,value in enumerate(var_list):
					data[value] = loop_par_list[index]
				filename = "completed_loop_state.pkl"
				save_loop_state(filename, data)
				#RESTART THE SCRIPT
				start_time = datetime.datetime.today().hour
				TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
				chat_id = "8439217985"
				message_profit = "Restarted_-2"
				url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
				requests.get(url).json() # this sends the message
				python=sys.executable
				time.sleep(3600)
				print(message_profit,flush=True)
				os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
			except kiteconnect.exceptions.GeneralException as N:
				print(N)
				
				var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
				loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
				
				for index,value in enumerate(var_list):
					data[value] = loop_par_list[index]
					filename = "completed_loop_state.pkl"
				save_loop_state(filename, data)
				#RESTART THE SCRIPT

				TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
				chat_id = "8439217985"
				message_profit = "Restarted_6"
				url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
				requests.get(url).json() # this sends the message
				python=sys.executable
				print(message_profit,flush=True)
				time.sleep(10)
				os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
			except kiteconnect.exceptions.PermissionException as O:
				print(O)
				start_time = datetime.datetime.today().hour
				TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
				chat_id = "8439217985"
				message_profit = "Password_resetted_for_the_day_2. Try relogin!!!"
				url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
				requests.get(url).json() # this sends the message
				sys.exit(message_profit)
			except kiteconnect.exceptions.InputException as x:
				print(x)
			
				
				var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
				loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
				
				for index,value in enumerate(var_list):
					data[value] = loop_par_list[index]
					filename = "completed_loop_state.pkl"
				save_loop_state(filename, data)
				#RESTART THE SCRIPT

				TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
				chat_id = "8439217985"
				message_profit = "Restarted_6"
				url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
				requests.get(url).json() # this sends the message
				python=sys.executable
				print(message_profit,flush=True)
				time.sleep(10)
				os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
			except kiteconnect.exceptions.DataException as d:
				print(d)
				
				var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
				loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
				
				for index,value in enumerate(var_list):
					data[value] = loop_par_list[index]
					filename = "completed_loop_state.pkl"
				save_loop_state(filename, data)
				#RESTART THE SCRIPT

				TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
				chat_id = "8439217985"
				message_profit = "Restarted_6"
				url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
				requests.get(url).json() # this sends the message
				python=sys.executable
				print(message_profit,flush=True)
				time.sleep(10)
				os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
			# print("\nfinal_ins_sell_x2={}\n".format(final_ins_sell),flush=True)
			# print("\nins_sell_x2={}\n".format(ins_sell))
			# print("\ndone_dict_x2={}\n".format(done_dict))
			# print("\nfinal_ins_buy_x2={}\n".format(final_ins_buy))
			# print("delete_list_x2={}".format(delete_list))
			# except KeyError as k:
			# 	print(k)
			# 	continue
			##############################
			# done_dict[x['tradingsymbol']] = [x['average_price'],x['quantity'],x['last_price'],x['pnl'],x['close_price'],instruments_dict[x['tradingsymbol']]['name'],instruments_dict[x['tradingsymbol']]['instrument_token'],x['tradingsymbol']]
			# print("DONNNNEE_DICT={}".format(done_dict))
			if first_time:
			#NEED TO CHECK THIS
				for key,value in final_ins_sell.items():
					#MONITOR THE CHANGE IN ITEMS FROM DONE DICT
					if instruments_dict[value[1]]['exchange']=="MCX":
						if datetime.datetime.today().time()<datetime.time(23,30):
							# final_ins_sell[x['instrument_token']]=[x['instrument_token'],x['tradingsymbol'],x['last_price'],x['close_price']]
							try:
								# print("KEY={}__VALUE={}".format(key,value))
								order_id = kite.place_order(tradingsymbol=value[1], exchange=instruments_dict[value[1]]['exchange'], quantity=done_dict[value[1]][5], transaction_type='SELL', order_type="LIMIT",price=value[2], product="NRML",  variety='regular',validity="TTL",validity_ttl=5)
								print("order_id = {}".format(order_id))
								waiting_list.add(key)
								
							except kiteconnect.exceptions.InputException as k:
								print(k)
								pass
							except kiteconnect.exceptions.GeneralException as k:
								print(k)
								pass

					elif instruments_dict[value[1]]['exchange']=="NFO":
						if datetime.time(9,20)>=datetime.datetime.today().time() and datetime.datetime.today().time() <=datetime.time(9,45):
							try:
								order_id = kite.place_order(tradingsymbol=value[1], exchange=instruments_dict[value[1]]['exchange'], quantity=instruments_dict[value[1]]['lot_size'], transaction_type='SELL', order_type="LIMIT",price=value[2], product="NRML",  variety='regular',validity="TTL",validity_ttl=5)
								
								
							except kiteconnect.exceptions.InputException as k:
								print(k)
								pass
							except kiteconnect.exceptions.GeneralException as k:
								print(k)
								pass

				###################################################################
				
				# for k,v in done_dict.items():
				# for k,v in done_dict.items():
				for key,value in final_ins_buy.items():
					#MONITOR THE CHANGE IN ITEMS FROM DONE DICT
					if instruments_dict[value[1]]['exchange']=="MCX":
						if datetime.datetime.today().time()<datetime.time(23,30):
							try:
								order_id = kite.place_order(tradingsymbol=value[1], exchange=instruments_dict[value[1]]['exchange'], quantity=instruments_dict[value[1]]['lot_size'], transaction_type='BUY', order_type="LIMIT",price=value[2], product="NRML", variety='regular',validity="TTL",validity_ttl=5)
								
							except kiteconnect.exceptions.InputException as k:
								print(k)
								pass
							except kiteconnect.exceptions.GeneralException as k:
								print(k)
								pass

					elif instruments_dict[value[1]]['exchange']=="NFO":
						if datetime.datetime.today().time()>=datetime.time(14,30) and datetime.datetime.today().time()<datetime.time(15,15):
							try:
								order_id = kite.place_order(tradingsymbol=value[1], exchange=instruments_dict[value[1]]['exchange'], quantity=instruments_dict[value[1]]['lot_size'], transaction_type='BUY', order_type="LIMIT",price=value[2], product="NRML", variety='regular',validity="TTL",validity_ttl=5)
								
							except kiteconnect.exceptions.InputException as k:
								print(k)
								pass
							except kiteconnect.exceptions.GeneralException as k:
								print(k)
								pass
				###################################################
			
				try:
					for x in kite.orders():
						if x['transaction_type']=="BUY":
							if x['status']=='COMPLETE':
								delete_waiting_list.add(x['instrument_token'])
								continue
							elif x['status']=="OPEN":
								order_id = kite.modify_order(order_id=x['order_id'],variety=x['variety'],quantity=x['quantity'],price=x['price'])
								waiting_dict[x['instrument_token']] = x
							elif x['status'] =="REJECTED":
								delete_waiting_list.add(x['instrument_token'])
								continue
							elif x['status'] =="CANCELLED":
								delete_waiting_list.add(x['instrument_token'])
								continue
							else:
								continue
						elif x['transaction_type']=="SELL":
							if ins_sell:
								if x['status']=='COMPLETE':
									delete_waiting_lxist.add(x['instrument_token'])
									continue
								elif x['status']=="OPEN":
									order_id = kite.modify_order(order_id=x['order_id'],variety=x['variety'],quantity=x['quantity'],price=x['price'])
									waiting_dict[x['instrument_token']] = x
								elif x['status'] =="REJECTED":
									delete_waiting_list.add(x['instrument_token'])
									continue
								elif x['status'] =="CANCELLED":
									delete_waiting_list.add(x['instrument_token'])
									continue
								else:
									continue
						else:
							if x['status']=='COMPLETE':
								delete_waiting_list.add(x['instrument_token'])
								continue
							elif x['status']=="OPEN":
								order_id = kite.modify_order(order_id=x['order_id'],variety=x['variety'],quantity=x['quantity'],price=final_ins_sell[x['instrument_token']][3])
								waiting_dict[x['instrument_token']] = x
							elif x['status'] =="REJECTED":
								delete_waiting_list.add(x['instrument_token'])
								continue
							elif x['status'] =="CANCELLED":
								delete_waiting_list.add(x['instrument_token'])
								continue
							else:
								continue
					#############################################################################################
					# final_ins_buy = {}

					# # -------------------------------------------------------
					# # Decide Source: Manual Override OR Auto Instruments
					# # -------------------------------------------------------
					# if manual_list:   # Manual override active
					# 	source_list = manual_list
					# 	print("Manual BUY override active")

					# elif instruments:  # Auto selection
					# 	source_list = instruments
					# 	print("Auto BUY selection active")

					# else:
					# 	source_list = []
					# 	print("No instruments available for BUY")

					# # -------------------------------------------------------
					# # Fetch Quotes
					# # -------------------------------------------------------
					# 	final_ins_buy = {}

					# 	# --------------------------------------------
					# 	# 1️⃣ AUTO POPULATION (original behavior)
					# 	# --------------------------------------------
					# 	if instruments:
					# 		quote = get_quotes(kite, instruments)

					# 		for k, v in quote.items():
					# 			final_ins_buy[v['instrument_token']] = [
					# 				v['instrument_token'],
					# 				instrument_token_dict[v['instrument_token']]['tradingsymbol'],
					# 				v['last_price'],
					# 				v['ohlc']['close'],
					# 				v['depth']['sell'][-1]['price'],
					# 				v['depth']['sell'][-1]['price']
					# 			]

					# 	# --------------------------------------------
					# 	# 2️⃣ MANUAL OVERRIDE (ADD / OVERRIDE entries)
					# 	# --------------------------------------------
					# 	if manual_list:
					# 		print("Manual BUY override injected")

					# 		quote_manual = get_quotes(kite, manual_list)

					# 		for k, v in quote_manual.items():
					# 			final_ins_buy[v['instrument_token']] = [
					# 				v['instrument_token'],
					# 				instrument_token_dict[v['instrument_token']]['tradingsymbol'],
					# 				v['last_price'],
					# 				v['ohlc']['close'],
					# 				v['depth']['sell'][-1]['price'],
					# 				v['depth']['sell'][-1]['price']
					# 			]
					#############################################################################################
				except kiteconnect.exceptions.NetworkException as L:
									
					var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
					loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
					
					for index,value in enumerate(var_list):
						data[value] = loop_par_list[index]
					filename = "completed_loop_state.pkl"
					save_loop_state(filename, data)
					#RESTART THE SCRIPT
					start_time = datetime.datetime.today().hour
					TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
					chat_id = "8439217985"
					message_profit = "Restarted_-2"
					url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
					requests.get(url).json() # this sends the message
					python=sys.executable
					time.sleep(3600)
					print(message_profit,flush=True)
					os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
				except kiteconnect.exceptions.GeneralException as N:
					print(N)
					
					var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
					loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
					
					for index,value in enumerate(var_list):
						data[value] = loop_par_list[index]
						filename = "completed_loop_state.pkl"
					save_loop_state(filename, data)
					#RESTART THE SCRIPT

					TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
					chat_id = "8439217985"
					message_profit = "Restarted_6"
					url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
					requests.get(url).json() # this sends the message
					python=sys.executable
					print(message_profit,flush=True)
					time.sleep(10)
					os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
				except kiteconnect.exceptions.PermissionException as O:
					print(O)
					start_time = datetime.datetime.today().hour
					TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
					chat_id = "8439217985"
					message_profit = "Password_resetted_for_the_day_2. Try relogin!!!"
					url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
					requests.get(url).json() # this sends the message
					sys.exit(message_profit)
				except kiteconnect.exceptions.InputException as x:
					print(x)
				
					
					var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
					loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
					
					for index,value in enumerate(var_list):
						data[value] = loop_par_list[index]
						filename = "completed_loop_state.pkl"
					save_loop_state(filename, data)
					#RESTART THE SCRIPT

					TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
					chat_id = "8439217985"
					message_profit = "Restarted_6"
					url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
					requests.get(url).json() # this sends the message
					python=sys.executable
					print(message_profit,flush=True)
					time.sleep(10)
					os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))
				except kiteconnect.exceptions.DataException as d:
					print(d)
					
					var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
					loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
					
					for index,value in enumerate(var_list):
						data[value] = loop_par_list[index]
						filename = "completed_loop_state.pkl"
					save_loop_state(filename, data)
					#RESTART THE SCRIPT

					TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
					chat_id = "8439217985"
					message_profit = "Restarted_6"
					url = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_profit}"
					requests.get(url).json() # this sends the message
					python=sys.executable
					print(message_profit,flush=True)
					time.sleep(10)
					os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename))

				for x in delete_waiting_list:
					try:
						del waiting_dict[x]
						# del done_dict[final_ins_sell[x][0]]
						del final_ins_sell[x]
						del final_ins_buy[x]
					except KeyError as k:
						print(k)
						continue
				initial_id = False

			# TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
			# chat_id = "8439217985"
			# # message_buy_1 = "Restarting_loop_successful_\n{}__\n{}__\n{}".format(list(final_ins_buy.values())[1],list(final_ins_sell.values())[1],kite_profit)
			# # message_buy_1 = "Restarting_loop_successful_{}\n_{}\n_{}\n_{}\n".format(final_ins_buy,final_ins_sell,kite_profit,total)
			# # print(message_buy_1)
			# url_1 = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_buy_1}"
			# requests.get(url_1).json()
			#############################################
			manual_list=[]
			if os.path.exists("load_loop_state.pkl"):
				os.remove("load_loop_state.pkl")
			if os.path.exists("completed_loop_state.pkl"):
				os.remove("completed_loop_state.pkl")
			after_memory = memory_usage()
			print(f"Memory usage before: {before_memory / 1024} KB",flush=True)
			print(f"Memory usage after: {after_memory / 1024} KB",flush=True)
			# ################################################################
			
			var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
			loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
			for index,value in enumerate(var_list):
				data[value] = loop_par_list[index]
			filename = "completed_loop_state_overall.pkl"
			save_loop_state(filename, data)
			# print("instruments_considered={}".format(instruments_considered),flush=True)
			# # print("\nbuyers_dict={}\n".format(buyers_dict),flush=True)
			# print("\ninstruments={}\n".format(done_dict[],flush=True)
			# print("\ninstruments_manual={}\n".format(instruments_manual),flush=True)
			# print("\nADDING_LIST={}\n".format(manual_list),flush=True)
			# print("\norders_to_execute_dict={}\n".format((orders_to_execute_dict)),flush=True)
			# print("\norder_param_basket={}\n".format(order_param_basket),flush=True)
			# print("\nNew_dict_changes_dict_last={}\n".format(dict_changes_dict.get_changes),flush=True)
			# print("CASH_last={}".format(cash),flush=True)
			# print("TOTAL_MARGIN_last={}".format(total),flush=True)
			# print("delete_final_list={}".format(delete_final_list),flush=True)
			# print("\nfinal_ins_sell_last={}\n".format(final_ins_sell),flush=True)
			# print("\nins_sell_last={}\n".format(ins_sell))
			# print("\ndone_dict_last={}\n".format(done_dict))
			# print("\nfinal_ins_buy_last={}\n".format(final_ins_buy))
			# print("waiting_dict_last={}".format(waiting_dict),flush=True)
			print("\nCASH_last={}\n".format(cash),flush=True)
			print("\nTOTAL_MARGIN_last={}\n".format(total),flush=True)
			# print("kite_profit_last={}".format(kite_profit),flush=True)

			##############################################
			##############################################
			buy_names = "\n".join(v[1] for v in final_ins_buy.values())
			sell_names = "\n".join(v[1] for v in final_ins_sell.values())
			TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
			chat_id = "8439217985"
			message_buy_1 = (
				"Restarting_loop_successful\n"
				"__BUY=\n{}\n"
				"__SELL=\n{}\n"
				"__PandL=\n{}\n"
				"_TOTAL=\n{}\n"
				"_DCD=\n{}\n"
			).format(
				buy_names,
				sell_names,
				kite_profit,
				total,
				dict_changes_dict.get_changes()
			)
			
			total = 0
			print(message_buy_1)
			url_1 = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_buy_1}"
			requests.get(url_1).json()
			# sys.exit("END")
			sleep_minutes = int(10)
			# if 60 % sleep_minutes != 0:
			# 	raise ValueError("Sleep interval must divide 60")

			now = datetime.datetime.now()

			next_minute = ((now.minute // sleep_minutes) + 1) * sleep_minutes

			if next_minute >= 60:
				next_run = (now + timedelta(hours=1)).replace(
					minute=0, second=0, microsecond=0
				)
			else:
				next_run = now.replace(
					minute=next_minute, second=0, microsecond=0
				)

			sleep_seconds = max(0, (next_run - now).total_seconds())
			var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
			loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
			for index,value in enumerate(var_list):
				data[value] = loop_par_list[index]
			filename_tod = "completed_loop_state_overall.pkl"
			save_loop_state(filename_tod, data)
			final_state=False
			var_list.extend(("first_time","final_ins_buy_manual","final_ins_sell","final_state","exchanges_dict","done_dict","waiting_dict","dict_changes_dict","instruments_dict","order_status_dict","id_first","id_second","final_ins_buy","instruments_considered","orders_complete_execute","manual_list","quote_error_dict","instruments","start_value","margin_error_dict","avoided_list_names_dict","keys_to_remove","orders_to_execute_dict","cash","current_id","initial_id","data","global_kite_last_order_placed","kite_profit","order_price","order_number","global_kite_transaction_type","quantity","basket_orders_dict","order_param_basket","avoided_list_symbols","basket_orders_list","total","interval_5","interval_15","from_date","to_date","var_list","loop_par_list"))
			loop_par_list.extend((first_time,final_ins_buy_manual,final_ins_sell,final_state,exchanges_dict,done_dict,waiting_dict,dict_changes_dict,instruments_dict,order_status_dict,id_first,id_second,final_ins_buy,instruments_considered,orders_complete_execute,manual_list,quote_error_dict,instruments,start_value,margin_error_dict,avoided_list_names_dict,keys_to_remove,orders_to_execute_dict,cash,current_id,initial_id,data,global_kite_last_order_placed,kite_profit,order_price,order_number,global_kite_transaction_type,quantity,basket_orders_dict,order_param_basket,avoided_list_symbols,basket_orders_list,total,interval_5,interval_15,from_date,to_date,var_list,loop_par_list))
			for index,value in enumerate(var_list):
				data[value] = loop_par_list[index]
			filename_tom = "completed_loop_state_overall_tomorrow.pkl"
			save_loop_state(filename_tom, data)
			print(f"Current time: {now.strftime('%H:%M:%S')}")
			print(f"Next run:     {next_run.strftime('%H:%M:%S')}")
			print(f"Sleeping for {int(sleep_seconds)} seconds...")
			time.sleep(sleep_seconds)
			python=sys.executable
			os.execl(python,python,"seshank_automation_kite_22_02_2025_17_decrypted_leg_working_re.py",str(filename_tod))

			# ###############################################
		except Exception as E:
			TOKEN = "8519027721:AAGdr0lycCpkMbk8_ZdOkU3qk6mEw-_H2CI"
			chat_id = "8439217985"
			message_buy_1 = "Some_global_error__{}\n".format(E)
			print(message_buy_1)
			url_1 = f"https://api.telegram.org/bot{TOKEN}/sendMessage?chat_id={chat_id}&text={message_buy_1}"
			requests.get(url_1).json()
			raise 
sleep_until_9am_once_per_day()
start()





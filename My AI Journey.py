# MY AI Journey Project
import random
print ("------------------------------------ ")
print ("Welcome To My journey ")
print ("==================================== ")
user_name = input ("Please enter your name: ")
user_city = input ("Please enter your city: ")
user_hobby = input (" Please enter your hobby: ")
print ("\n Your Profile")
print ("Name:", user_name)
print ("city:",user_city)
print ("hobby:",user_hobby)
print ("\n Lets's Check your eligibilty")
user_age = input ("Please enter your age:")
age_number = int(user_age)
if age_number >= 18:
    print("status: You are an adult .You are eligible to AI Integration")
else:
    print ("status: You are a minor. Keep Learning,and you will be ready soon ")    
print ("\n Enter your Top 3 Hobbies")
Hobbies_list =[]
for i in range(3):
    hobby = input(f"Enter hobby{i+1}: ")
    Hobbies_list.appen(hobby)
print ("\n Your Top 3 Hobbies are: ")
for h in Hobbies_list:
    print("-"+h)
def check_eligibility(age):
    if age >=18:
        return " You are eligible"
    else:
        return "You are not eligible yet"
print("\n Testing Fuction   ")
result = check_eligibility(age_number)
print ("Function Result :", result)
print("\n  Your AI Career Suggestion ")
career_options =[
    "AI Prompt Engineer"
    "Machine Learning Developer"
    "AI Automation Expert"
    "AI Integration Developer"
] 
